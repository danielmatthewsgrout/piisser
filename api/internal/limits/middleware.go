package limits

import (
	"encoding/json"
	"net/http"
)

type problem struct {
	Type   string `json:"type"`
	Title  string `json:"title"`
	Status int    `json:"status"`
	Detail string `json:"detail"`
}

func NewMiddleware(resolver *Resolver, limiter *SourceLimiter, maxConcurrent int) func(http.Handler) http.Handler {
	sem := make(chan struct{}, maxConcurrent)
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			source, err := resolver.Resolve(r.RemoteAddr, r.Header.Get("X-Forwarded-For"))
			if err != nil {
				writeProblem(w, problem{
					Type:   "https://piisser.dev/problems/bad-request",
					Title:  "Bad Request",
					Status: http.StatusBadRequest,
					Detail: "Unable to determine request source.",
				})
				return
			}
			if !limiter.Allow(source) {
				writeProblem(w, problem{
					Type:   "https://piisser.dev/problems/rate-limit",
					Title:  "Too Many Requests",
					Status: http.StatusTooManyRequests,
					Detail: "Request rate limit exceeded.",
				})
				return
			}
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
				next.ServeHTTP(w, r)
			default:
				writeProblem(w, problem{
					Type:   "https://piisser.dev/problems/concurrency-limit",
					Title:  "Too Many Requests",
					Status: http.StatusTooManyRequests,
					Detail: "Request concurrency limit exceeded.",
				})
			}
		})
	}
}

func writeProblem(w http.ResponseWriter, p problem) {
	w.Header().Set("Content-Type", "application/problem+json")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(p.Status)
	_ = json.NewEncoder(w).Encode(p)
}
