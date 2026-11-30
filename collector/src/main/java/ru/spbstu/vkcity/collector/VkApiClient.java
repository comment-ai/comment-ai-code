package ru.spbstu.vkcity.collector;

import java.io.IOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

/**
 * Минимальный клиент VK API.
 */
class VkApiClient {
    private static final Logger LOG = LoggerFactory.getLogger(VkApiClient.class);
    private static final String API_VERSION = "5.199";
    private static final String API_BASE_URL = "https://api.vk.com/method/";
    private static final Set<Integer> RETRYABLE = Set.of(1, 6, 9, 10);
    private static final int MAX_RETRIES = 5;
    private static final long BASE_DELAY_MS = 350;

    private final String token;
    private final HttpClient http;
    private final ObjectMapper mapper = new ObjectMapper();
    private final RateLimiter rateLimiter;

    VkApiClient(String token, double requestsPerSecond) {
        this.token = token;
        this.http = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(30))
                .version(HttpClient.Version.HTTP_1_1)
                .build();
        this.rateLimiter = new RateLimiter(requestsPerSecond);
    }

    JsonNode call(String method, Map<String, Object> params) throws VkApiException {
        Map<String, Object> form = new LinkedHashMap<>(params);
        form.put("access_token", token);
        form.put("v", API_VERSION);
        String body = encodeForm(form);

        VkApiException lastError = null;
        for (int attempt = 0; attempt < MAX_RETRIES; attempt++) {
            rateLimiter.acquire();
            try {
                HttpRequest req = HttpRequest.newBuilder(URI.create(API_BASE_URL + method))
                        .timeout(Duration.ofSeconds(30))
                        .header("Content-Type", "application/x-www-form-urlencoded")
                        .POST(HttpRequest.BodyPublishers.ofString(body))
                        .build();
                HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
                if (resp.statusCode() / 100 == 2) {
                    JsonNode node = mapper.readTree(resp.body());
                    JsonNode err = node.get("error");
                    if (err == null) return node.get("response");

                    int code = err.path("error_code").asInt(-1);
                    lastError = new VkApiException(code, err.path("error_msg").asText("Unknown error"));
                    if (!RETRYABLE.contains(code)) throw lastError;
                } else {
                    lastError = new VkApiException(-1, "HTTP " + resp.statusCode());
                }
            } catch (IOException e) {
                lastError = new VkApiException(-1, "HTTP error: " + e.getMessage());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new VkApiException(-1, "interrupted");
            }

            long delay = (long) (BASE_DELAY_MS * Math.pow(2, attempt));
            LOG.warn("{}: попытка {} не удалась ({}), повтор через {} мс", method, attempt + 1, lastError.getMessage(), delay);
            sleep(delay);
        }
        throw lastError;
    }

    private static void sleep(long ms) {
        try {
            Thread.sleep(ms);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private static String encodeForm(Map<String, Object> params) {
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, Object> e : params.entrySet()) {
            if (sb.length() > 0) sb.append('&');
            sb.append(URLEncoder.encode(e.getKey(), StandardCharsets.UTF_8))
              .append('=')
              .append(URLEncoder.encode(String.valueOf(e.getValue()), StandardCharsets.UTF_8));
        }
        return sb.toString();
    }

    static class VkApiException extends Exception {
        final int code;

        VkApiException(int code, String message) {
            super("VK API error " + code + ": " + message);
            this.code = code;
        }
    }
}
