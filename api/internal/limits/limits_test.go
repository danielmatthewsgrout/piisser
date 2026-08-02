package limits

import (
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock(now time.Time) *fakeClock {
	return &fakeClock{now: now}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}

func mustCIDR(t *testing.T, cidr string) *net.IPNet {
	t.Helper()
	_, network, err := net.ParseCIDR(cidr)
	if err != nil {
		t.Fatal(err)
	}
	return network
}

func TestResolveDirectPeer(t *testing.T) {
	resolver := NewResolver(nil)
	got, err := resolver.Resolve("203.0.113.10:54321", "")
	if err != nil {
		t.Fatal(err)
	}
	want := netip.MustParseAddr("203.0.113.10")
	if got != want {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestResolveMalformedRemoteAddr(t *testing.T) {
	resolver := NewResolver(nil)
	_, err := resolver.Resolve("not-an-address", "")
	if err == nil {
		t.Fatal("expected error")
	}
	if strings.Contains(err.Error(), "not-an-address") {
		t.Fatalf("error leaked remote address: %v", err)
	}
}

func TestResolveIgnoresSpoofedForwardedFor(t *testing.T) {
	resolver := NewResolver(nil)
	got, err := resolver.Resolve("198.51.100.20:4000", "203.0.113.99, 198.51.100.1")
	if err != nil {
		t.Fatal(err)
	}
	want := netip.MustParseAddr("198.51.100.20")
	if got != want {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestResolveTrustedProxySingleHop(t *testing.T) {
	resolver := NewResolver([]*net.IPNet{mustCIDR(t, "10.0.0.0/8")})
	got, err := resolver.Resolve("10.0.0.5:443", "203.0.113.44")
	if err != nil {
		t.Fatal(err)
	}
	want := netip.MustParseAddr("203.0.113.44")
	if got != want {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestResolveTrustedProxyWalksRightToLeft(t *testing.T) {
	resolver := NewResolver([]*net.IPNet{
		mustCIDR(t, "10.0.0.0/8"),
		mustCIDR(t, "192.168.0.0/16"),
	})
	got, err := resolver.Resolve("10.0.0.2:80", "203.0.113.7, 192.168.1.4, 10.0.0.9")
	if err != nil {
		t.Fatal(err)
	}
	want := netip.MustParseAddr("203.0.113.7")
	if got != want {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestResolveTrustedProxyAllTrustedReturnsLeftmost(t *testing.T) {
	resolver := NewResolver([]*net.IPNet{mustCIDR(t, "10.0.0.0/8")})
	got, err := resolver.Resolve("10.0.0.1:80", "10.0.0.3, 10.0.0.4, 10.0.0.5")
	if err != nil {
		t.Fatal(err)
	}
	want := netip.MustParseAddr("10.0.0.3")
	if got != want {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestResolveMalformedForwardedAddress(t *testing.T) {
	resolver := NewResolver([]*net.IPNet{mustCIDR(t, "10.0.0.0/8")})
	_, err := resolver.Resolve("10.0.0.1:80", "not-an-ip, 10.0.0.2")
	if err == nil {
		t.Fatal("expected error")
	}
	if strings.Contains(err.Error(), "not-an-ip") {
		t.Fatalf("error leaked forwarded address: %v", err)
	}
}

func TestResolveNormalizesIPv4MappedIPv6(t *testing.T) {
	resolver := NewResolver(nil)
	got, err := resolver.Resolve("[::ffff:203.0.113.55]:9000", "")
	if err != nil {
		t.Fatal(err)
	}
	want := netip.MustParseAddr("203.0.113.55")
	if got != want {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestResolveTrustedIPv6CIDR(t *testing.T) {
	resolver := NewResolver([]*net.IPNet{mustCIDR(t, "2001:db8::/32")})
	got, err := resolver.Resolve("[2001:db8::1]:443", "203.0.113.8, 2001:db8:abcd::2")
	if err != nil {
		t.Fatal(err)
	}
	want := netip.MustParseAddr("203.0.113.8")
	if got != want {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestSourceLimiterBurstAndRefill(t *testing.T) {
	clock := newFakeClock(time.Unix(1_700_000_000, 0).UTC())
	limiter := NewSourceLimiter(60, 10, 100, time.Minute, clock)
	source := netip.MustParseAddr("203.0.113.1")

	for i := 0; i < 10; i++ {
		if !limiter.Allow(source) {
			t.Fatalf("burst token %d denied", i)
		}
	}
	if limiter.Allow(source) {
		t.Fatal("expected burst exhaustion")
	}

	clock.Advance(time.Second)
	if !limiter.Allow(source) {
		t.Fatal("expected one token after one second at 60/min")
	}
	if limiter.Allow(source) {
		t.Fatal("expected empty bucket after single refill token")
	}
}

func TestSourceLimiterIndependentSources(t *testing.T) {
	clock := newFakeClock(time.Unix(1_700_000_000, 0).UTC())
	limiter := NewSourceLimiter(60, 1, 100, time.Minute, clock)
	a := netip.MustParseAddr("203.0.113.1")
	b := netip.MustParseAddr("203.0.113.2")

	if !limiter.Allow(a) {
		t.Fatal("source a denied")
	}
	if limiter.Allow(a) {
		t.Fatal("source a should be exhausted")
	}
	if !limiter.Allow(b) {
		t.Fatal("source b should be independent")
	}
}

func TestSourceLimiterTTLExpiry(t *testing.T) {
	clock := newFakeClock(time.Unix(1_700_000_000, 0).UTC())
	limiter := NewSourceLimiter(60, 1, 100, time.Minute, clock)
	source := netip.MustParseAddr("203.0.113.3")

	if !limiter.Allow(source) {
		t.Fatal("initial allow failed")
	}
	if limiter.Allow(source) {
		t.Fatal("expected exhausted")
	}

	clock.Advance(time.Minute + time.Second)
	if !limiter.Allow(source) {
		t.Fatal("expected fresh bucket after TTL expiry")
	}
}

func TestSourceLimiterCapacityEvictsOldest(t *testing.T) {
	clock := newFakeClock(time.Unix(1_700_000_000, 0).UTC())
	limiter := NewSourceLimiter(60, 1, 2, time.Hour, clock)
	a := netip.MustParseAddr("203.0.113.10")
	b := netip.MustParseAddr("203.0.113.11")
	c := netip.MustParseAddr("203.0.113.12")

	if !limiter.Allow(a) {
		t.Fatal("a denied")
	}
	clock.Advance(time.Millisecond)
	if !limiter.Allow(b) {
		t.Fatal("b denied")
	}
	clock.Advance(time.Millisecond)
	if !limiter.Allow(c) {
		t.Fatal("c denied")
	}

	if limiter.Allow(b) {
		t.Fatal("b should still be present and exhausted")
	}
	if !limiter.Allow(a) {
		t.Fatal("oldest entry a should have been evicted and recreated")
	}
}

func TestSourceLimiterConcurrentAccess(t *testing.T) {
	clock := newFakeClock(time.Unix(1_700_000_000, 0).UTC())
	limiter := NewSourceLimiter(60, 100, 1000, time.Hour, clock)
	source := netip.MustParseAddr("203.0.113.50")

	var wg sync.WaitGroup
	var allowed atomic.Int64
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 10; j++ {
				if limiter.Allow(source) {
					allowed.Add(1)
				}
			}
		}()
	}
	wg.Wait()
	if got := allowed.Load(); got != 100 {
		t.Fatalf("allowed %d, want 100", got)
	}
}

func TestMiddlewareRateLimitReturns429Problem(t *testing.T) {
	const marker = "203.0.113.77"
	clock := newFakeClock(time.Unix(1_700_000_000, 0).UTC())
	resolver := NewResolver(nil)
	limiter := NewSourceLimiter(60, 1, 100, time.Hour, clock)
	handler := NewMiddleware(resolver, limiter, 8)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	req1 := httptest.NewRequest(http.MethodPost, "/api/v1/find/ascii", strings.NewReader("first"))
	req1.RemoteAddr = marker + ":1234"
	rec1 := httptest.NewRecorder()
	handler.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusOK {
		t.Fatalf("first status %d", rec1.Code)
	}

	req2 := httptest.NewRequest(http.MethodPost, "/api/v1/find/ascii", strings.NewReader("second"))
	req2.RemoteAddr = marker + ":1235"
	rec2 := httptest.NewRecorder()
	handler.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusTooManyRequests {
		t.Fatalf("second status %d", rec2.Code)
	}
	assertProblem(t, rec2, http.StatusTooManyRequests)
	assertNoLeak(t, rec2, marker)
	if req2.Body == nil {
		t.Fatal("body should remain unread by middleware")
	}
	body, err := io.ReadAll(req2.Body)
	if err != nil {
		t.Fatal(err)
	}
	if string(body) != "second" {
		t.Fatalf("middleware consumed body: %q", body)
	}
}

func TestMiddlewareConcurrencyReturns429AndReleases(t *testing.T) {
	const marker = "198.51.100.66"
	clock := newFakeClock(time.Unix(1_700_000_000, 0).UTC())
	resolver := NewResolver(nil)
	limiter := NewSourceLimiter(60, 100, 100, time.Hour, clock)

	started := make(chan struct{})
	release := make(chan struct{})
	var hold atomic.Bool
	hold.Store(true)
	handler := NewMiddleware(resolver, limiter, 1)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hold.Load() {
			started <- struct{}{}
			<-release
		}
		w.WriteHeader(http.StatusOK)
	}))

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		req := httptest.NewRequest(http.MethodPost, "/", nil)
		req.RemoteAddr = "203.0.113.1:1"
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
	}()
	<-started

	blocked := httptest.NewRequest(http.MethodPost, "/", nil)
	blocked.RemoteAddr = marker + ":2"
	blockedRec := httptest.NewRecorder()
	handler.ServeHTTP(blockedRec, blocked)
	if blockedRec.Code != http.StatusTooManyRequests {
		t.Fatalf("blocked status %d", blockedRec.Code)
	}
	assertProblem(t, blockedRec, http.StatusTooManyRequests)
	assertNoLeak(t, blockedRec, marker)

	hold.Store(false)
	close(release)
	wg.Wait()

	okReq := httptest.NewRequest(http.MethodPost, "/", nil)
	okReq.RemoteAddr = "203.0.113.2:3"
	okRec := httptest.NewRecorder()
	handler.ServeHTTP(okRec, okReq)
	if okRec.Code != http.StatusOK {
		t.Fatalf("after release status %d", okRec.Code)
	}
}

func TestMiddlewareReleasesConcurrencyAfterPanic(t *testing.T) {
	clock := newFakeClock(time.Unix(1_700_000_000, 0).UTC())
	resolver := NewResolver(nil)
	limiter := NewSourceLimiter(60, 100, 100, time.Hour, clock)
	var panicOnce atomic.Bool
	handler := NewMiddleware(resolver, limiter, 1)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !panicOnce.Swap(true) {
			panic("boom")
		}
		w.WriteHeader(http.StatusNoContent)
	}))

	func() {
		defer func() { _ = recover() }()
		req := httptest.NewRequest(http.MethodPost, "/", nil)
		req.RemoteAddr = "203.0.113.9:9"
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
	}()

	okReq := httptest.NewRequest(http.MethodPost, "/", nil)
	okReq.RemoteAddr = "203.0.113.10:10"
	okRec := httptest.NewRecorder()
	handler.ServeHTTP(okRec, okReq)
	if okRec.Code != http.StatusNoContent {
		t.Fatalf("slot not released after panic: status %d", okRec.Code)
	}
}

func assertProblem(t *testing.T, rec *httptest.ResponseRecorder, status int) {
	t.Helper()
	ct := rec.Header().Get("Content-Type")
	if ct != "application/problem+json" {
		t.Fatalf("content-type %q", ct)
	}
	var problem struct {
		Type   string `json:"type"`
		Title  string `json:"title"`
		Status int    `json:"status"`
		Detail string `json:"detail"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &problem); err != nil {
		t.Fatal(err)
	}
	if problem.Status != status {
		t.Fatalf("problem status %d", problem.Status)
	}
	if !strings.HasPrefix(problem.Type, "https://piisser.dev/problems/") {
		t.Fatalf("problem type %q", problem.Type)
	}
	if problem.Title == "" || problem.Detail == "" {
		t.Fatalf("missing title/detail: %+v", problem)
	}
}

func assertNoLeak(t *testing.T, rec *httptest.ResponseRecorder, marker string) {
	t.Helper()
	if strings.Contains(rec.Body.String(), marker) {
		t.Fatalf("response body leaked source marker %q", marker)
	}
	for key, values := range rec.Header() {
		for _, value := range values {
			if strings.Contains(value, marker) {
				t.Fatalf("header %s leaked source marker %q", key, marker)
			}
		}
	}
}
