package ru.spbstu.vkcity.collector;

import java.io.IOException;

import com.fasterxml.jackson.databind.JsonNode;

/**
 * Куда сборщик отдаёт сырые ответы VK API.
 */
interface Sink extends AutoCloseable {
    void group(JsonNode group) throws IOException;

    void post(JsonNode post) throws IOException;

    void comment(JsonNode comment) throws IOException;

    @Override
    void close() throws IOException;
}
