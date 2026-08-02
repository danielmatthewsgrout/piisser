package limits

import (
	"net/netip"
	"sync"
	"time"

	"golang.org/x/time/rate"
)

type Clock interface {
	Now() time.Time
}

type realClock struct{}

func (realClock) Now() time.Time { return time.Now() }

type sourceEntry struct {
	limiter  *rate.Limiter
	lastSeen time.Time
}

type SourceLimiter struct {
	mu                sync.Mutex
	entries           map[netip.Addr]*sourceEntry
	requestsPerMinute int
	burst             int
	capacity          int
	ttl               time.Duration
	clock             Clock
}

func NewSourceLimiter(requestsPerMinute, burst, capacity int, ttl time.Duration, clock Clock) *SourceLimiter {
	if clock == nil {
		clock = realClock{}
	}
	return &SourceLimiter{
		entries:           make(map[netip.Addr]*sourceEntry),
		requestsPerMinute: requestsPerMinute,
		burst:             burst,
		capacity:          capacity,
		ttl:               ttl,
		clock:             clock,
	}
}

func (l *SourceLimiter) Allow(source netip.Addr) bool {
	now := l.clock.Now()
	source = source.Unmap()

	l.mu.Lock()
	defer l.mu.Unlock()

	l.expireLocked(now)

	entry, ok := l.entries[source]
	if !ok {
		l.evictOldestLocked()
		entry = &sourceEntry{
			limiter: rate.NewLimiter(rate.Limit(l.requestsPerMinute)/60, l.burst),
		}
		l.entries[source] = entry
	}
	entry.lastSeen = now
	return entry.limiter.AllowN(now, 1)
}

func (l *SourceLimiter) expireLocked(now time.Time) {
	for addr, entry := range l.entries {
		if now.Sub(entry.lastSeen) > l.ttl {
			delete(l.entries, addr)
		}
	}
}

func (l *SourceLimiter) evictOldestLocked() {
	if len(l.entries) < l.capacity {
		return
	}
	var oldestAddr netip.Addr
	var oldestTime time.Time
	first := true
	for addr, entry := range l.entries {
		if first || entry.lastSeen.Before(oldestTime) {
			oldestAddr = addr
			oldestTime = entry.lastSeen
			first = false
		}
	}
	if !first {
		delete(l.entries, oldestAddr)
	}
}
