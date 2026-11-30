package ru.spbstu.vkcity.collector;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.ZoneId;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import picocli.CommandLine;
import picocli.CommandLine.Command;
import picocli.CommandLine.Option;

@Command(name = "vk-collector", mixinStandardHelpOptions = true,
        description = "Собирает посты и комментарии из пабликов VK и отправляет их в Kafka и/или в JSONL-файлы")
public class Main implements Callable<Integer> {
    private static final Logger LOG = LoggerFactory.getLogger(Main.class);

    enum SinkType { kafka, file, both }

    @Option(names = "--token", description = "Ключ доступа VK (по умолчанию VK_TOKEN из окружения или .env)")
    String token;

    @Option(names = "--groups", split = ",", description = "Паблики через запятую: screen_name, ссылка, club123 или id")
    List<String> groups = new ArrayList<>();

    @Option(names = "--groups-file", description = "CSV со списком пабликов (первая колонка — screen_name), например config/sources.csv")
    Path groupsFile;

    @Option(names = "--since", description = "Посты не раньше даты, yyyy-MM-dd")
    LocalDate since;

    @Option(names = "--until", description = "Посты не позже даты, yyyy-MM-dd")
    LocalDate until;

    @Option(names = "--max-posts", description = "Максимум постов на паблик")
    Integer maxPosts;

    @Option(names = "--no-comments", description = "Не собирать комментарии")
    boolean noComments;

    @Option(names = "--rps", defaultValue = "${env:VK_RPS:-3}", description = "Запросов к VK API в секунду (по умолчанию: ${DEFAULT-VALUE})")
    double rps;

    @Option(names = "--sink", defaultValue = "${env:COLLECTOR_SINK:-file}", description = "kafka | file | both (по умолчанию: ${DEFAULT-VALUE})")
    SinkType sinkType;

    @Option(names = "--out-dir", defaultValue = "data", description = "Папка для JSONL (по умолчанию: ${DEFAULT-VALUE})")
    Path outDir;

    @Option(names = "--kafka-bootstrap", defaultValue = "${env:KAFKA_BOOTSTRAP_SERVERS:-localhost:9094}")
    String kafkaBootstrap;

    @Option(names = "--topic-prefix", defaultValue = "${env:KAFKA_TOPIC_PREFIX:-vk.raw.}")
    String topicPrefix;

    @Option(names = "--every-minutes", defaultValue = "0",
            description = "Режим наблюдения: повторять сбор каждые N минут (0 — один проход)")
    int everyMinutes;

    @Option(names = "--lookback-days", defaultValue = "3",
            description = "В режиме наблюдения пересобирать посты за последние N дней, чтобы обновить лайки и комментарии")
    int lookbackDays;

    @Override
    public Integer call() throws Exception {
        if (token == null || token.isBlank()) token = System.getenv("VK_TOKEN");
        if (token == null || token.isBlank()) token = readDotEnv(Path.of(".env"), "VK_TOKEN");
        if (token == null || token.isBlank()) {
            System.err.println("Не найден ключ VK: передайте --token, задайте VK_TOKEN или положите его в .env");
            return 2;
        }
        if (groupsFile != null) groups.addAll(readGroupsFile(groupsFile));
        if (groups.isEmpty()) {
            System.err.println("Укажите паблики: --groups или --groups-file");
            return 2;
        }

        VkApiClient client = new VkApiClient(token, rps);
        LocalDate from = since;
        do {
            long failed = runOnce(client, from, until);
            if (failed > 0) {
                LOG.error("Не доставлено в Kafka сообщений: {}", failed);
                if (everyMinutes <= 0) return 1;
            }
            if (everyMinutes > 0) {
                LOG.info("Следующий проход через {} мин", everyMinutes);
                Thread.sleep(everyMinutes * 60_000L);
                from = LocalDate.now(ZoneId.of("Europe/Moscow")).minusDays(lookbackDays);
            }
        } while (everyMinutes > 0);
        return 0;
    }

    private long runOnce(VkApiClient client, LocalDate from, LocalDate to) throws IOException {
        FileSink file = sinkType != SinkType.kafka ? new FileSink(outDir) : null;
        KafkaSink kafka = sinkType != SinkType.file ? new KafkaSink(kafkaBootstrap, topicPrefix) : null;
        try (Sink sink = combine(file, kafka)) {
            new Collector(client, sink, maxPosts, !noComments).run(groups, from, to);
        }
        if (file != null) LOG.info("Файлы: {}", file.runDir.toAbsolutePath());
        return kafka == null ? 0 : kafka.failedCount();
    }

    private static Sink combine(Sink a, Sink b) {
        if (a == null) return b;
        if (b == null) return a;
        return new Sink() {
            @Override public void group(com.fasterxml.jackson.databind.JsonNode g) throws IOException { a.group(g); b.group(g); }
            @Override public void post(com.fasterxml.jackson.databind.JsonNode p) throws IOException { a.post(p); b.post(p); }
            @Override public void comment(com.fasterxml.jackson.databind.JsonNode c) throws IOException { a.comment(c); b.comment(c); }
            @Override public void close() throws IOException {
                try { a.close(); } finally { b.close(); }
            }
        };
    }

    static List<String> readGroupsFile(Path file) throws IOException {
        List<String> out = new ArrayList<>();
        for (String line : Files.readAllLines(file)) {
            line = line.strip();
            if (line.isEmpty() || line.startsWith("#")) continue;
            String first = line.split(",", 2)[0].strip();
            if (first.equalsIgnoreCase("screen_name")) continue;
            out.add(first);
        }
        return out;
    }

    private static String readDotEnv(Path file, String key) throws IOException {
        if (!Files.exists(file)) return null;
        for (String line : Files.readAllLines(file)) {
            line = line.strip();
            if (line.startsWith(key + "=")) return line.substring(key.length() + 1).strip();
        }
        return null;
    }

    public static void main(String[] args) {
        CommandLine cli = new CommandLine(new Main());
        cli.registerConverter(LocalDate.class, LocalDate::parse);
        cli.setCaseInsensitiveEnumValuesAllowed(true);
        System.exit(cli.execute(args));
    }
}
