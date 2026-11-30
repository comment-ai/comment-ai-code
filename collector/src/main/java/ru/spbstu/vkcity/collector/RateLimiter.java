package ru.spbstu.vkcity.collector;

import java.util.concurrent.locks.ReentrantLock;

/** Потокобезопасный ограничитель частоты: не чаще N запросов в секунду. */
class RateLimiter {
    private final long intervalNanos;
    private final ReentrantLock lock = new ReentrantLock();
    private long lastNanos = 0L;

    RateLimiter(double requestsPerSecond) {
        this.intervalNanos = (long) (1_000_000_000L / Math.max(0.1, requestsPerSecond));
    }

    void acquire() {
        lock.lock();
        try {
            long wait = intervalNanos - (System.nanoTime() - lastNanos);
            if (wait > 0) {
                try {
                    Thread.sleep(wait / 1_000_000L, (int) (wait % 1_000_000L));
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
            lastNanos = System.nanoTime();
        } finally {
            lock.unlock();
        }
    }
}
