package config

import (
	"encoding/base64"
	"fmt"
	"net"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

type Settings struct {
	ListenAddress          string
	InferenceURL           *url.URL
	MaxInputBytes          int64
	MultipartOverheadBytes int64
	InferenceTimeout       time.Duration
	InferenceReadyTimeout  time.Duration
	RequestsPerMinute      int
	RateBurst              int
	RateMaxEntries         int
	RateEntryTTL           time.Duration
	MaxConcurrent          int
	TrustedProxies         []*net.IPNet
	PatternsFile           string
	ProfanityList          string
	ProfanityMinConfidence float64
	HMACKey                []byte
	MaxImageBytes          int64
	TesseractBin           string
	TessdataDir            string
	OCRTimeout             time.Duration
}

func Load(getenv func(string) string) (Settings, error) {
	settings := Settings{
		ListenAddress:          valueOrDefault(getenv("PIISSER_LISTEN_ADDRESS"), ":8080"),
		PatternsFile:           getenv("PIISSER_PATTERNS_FILE"),
		ProfanityList:          getenv("PIISSER_PROFANITY_LIST"),
		ProfanityMinConfidence: 0.70,
		MaxInputBytes:          1_048_576,
		MultipartOverheadBytes: 65_536,
		InferenceTimeout:       5 * time.Second,
		InferenceReadyTimeout:  120 * time.Second,
		RequestsPerMinute:      60,
		RateBurst:              10,
		RateMaxEntries:         10_000,
		RateEntryTTL:           10 * time.Minute,
		MaxConcurrent:          32,
		MaxImageBytes:          10_485_760,
		TesseractBin:           "tesseract",
		OCRTimeout:             10 * time.Second,
	}

	var err error
	if raw := getenv("PIISSER_MAX_INPUT_BYTES"); raw != "" {
		settings.MaxInputBytes, err = strconv.ParseInt(raw, 10, 64)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_MAX_INPUT_BYTES: %w", err)
		}
	}
	if raw := getenv("PIISSER_MULTIPART_OVERHEAD_BYTES"); raw != "" {
		settings.MultipartOverheadBytes, err = strconv.ParseInt(raw, 10, 64)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_MULTIPART_OVERHEAD_BYTES: %w", err)
		}
	}
	if raw := getenv("PIISSER_INFERENCE_TIMEOUT"); raw != "" {
		settings.InferenceTimeout, err = time.ParseDuration(raw)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_INFERENCE_TIMEOUT: %w", err)
		}
	}
	if raw := getenv("PIISSER_INFERENCE_READY_TIMEOUT"); raw != "" {
		settings.InferenceReadyTimeout, err = time.ParseDuration(raw)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_INFERENCE_READY_TIMEOUT: %w", err)
		}
	}
	if raw := getenv("PIISSER_REQUESTS_PER_MINUTE"); raw != "" {
		settings.RequestsPerMinute, err = strconv.Atoi(raw)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_REQUESTS_PER_MINUTE: %w", err)
		}
	}
	if raw := getenv("PIISSER_RATE_BURST"); raw != "" {
		settings.RateBurst, err = strconv.Atoi(raw)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_RATE_BURST: %w", err)
		}
	}
	if raw := getenv("PIISSER_RATE_MAX_ENTRIES"); raw != "" {
		settings.RateMaxEntries, err = strconv.Atoi(raw)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_RATE_MAX_ENTRIES: %w", err)
		}
	}
	if raw := getenv("PIISSER_RATE_ENTRY_TTL"); raw != "" {
		settings.RateEntryTTL, err = time.ParseDuration(raw)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_RATE_ENTRY_TTL: %w", err)
		}
	}
	if raw := getenv("PIISSER_MAX_CONCURRENT"); raw != "" {
		settings.MaxConcurrent, err = strconv.Atoi(raw)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_MAX_CONCURRENT: %w", err)
		}
	}
	if raw := getenv("PIISSER_MAX_IMAGE_BYTES"); raw != "" {
		settings.MaxImageBytes, err = strconv.ParseInt(raw, 10, 64)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_MAX_IMAGE_BYTES: %w", err)
		}
	}
	if raw := getenv("PIISSER_TESSERACT_BIN"); raw != "" {
		settings.TesseractBin = raw
	}
	settings.TessdataDir = getenv("PIISSER_TESSDATA_DIR")
	if raw := getenv("PIISSER_OCR_TIMEOUT"); raw != "" {
		settings.OCRTimeout, err = time.ParseDuration(raw)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_OCR_TIMEOUT: %w", err)
		}
	}
	if raw := getenv("PIISSER_PROFANITY_MIN_CONFIDENCE"); raw != "" {
		settings.ProfanityMinConfidence, err = strconv.ParseFloat(raw, 64)
		if err != nil {
			return Settings{}, fmt.Errorf("PIISSER_PROFANITY_MIN_CONFIDENCE: %w", err)
		}
	}

	inferenceRaw := valueOrDefault(getenv("PIISSER_INFERENCE_URL"), "http://127.0.0.1:8091")
	settings.InferenceURL, err = parseInferenceURL(inferenceRaw)
	if err != nil {
		return Settings{}, err
	}

	settings.TrustedProxies, err = parseTrustedProxies(getenv("PIISSER_TRUSTED_PROXY_CIDRS"))
	if err != nil {
		return Settings{}, err
	}

	settings.HMACKey, err = loadHMACKey(getenv("PIISSER_HMAC_KEY_FILE"))
	if err != nil {
		return Settings{}, err
	}

	if err := validateLimits(settings); err != nil {
		return Settings{}, err
	}

	return settings, nil
}

func valueOrDefault(value, fallback string) string {
	if value == "" {
		return fallback
	}
	return value
}

func parseInferenceURL(raw string) (*url.URL, error) {
	parsed, err := url.Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("PIISSER_INFERENCE_URL: %w", err)
	}
	if parsed.Scheme != "http" {
		return nil, fmt.Errorf("PIISSER_INFERENCE_URL: scheme must be http")
	}
	if parsed.User != nil {
		return nil, fmt.Errorf("PIISSER_INFERENCE_URL: user info is not allowed")
	}
	if parsed.Fragment != "" {
		return nil, fmt.Errorf("PIISSER_INFERENCE_URL: fragment is not allowed")
	}
	host := parsed.Hostname()
	ip := net.ParseIP(host)
	if ip == nil || !ip.IsLoopback() {
		return nil, fmt.Errorf("PIISSER_INFERENCE_URL: host must be loopback")
	}
	return parsed, nil
}

func parseTrustedProxies(raw string) ([]*net.IPNet, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, nil
	}
	parts := strings.Split(raw, ",")
	networks := make([]*net.IPNet, 0, len(parts))
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		_, network, err := net.ParseCIDR(part)
		if err != nil {
			return nil, fmt.Errorf("PIISSER_TRUSTED_PROXY_CIDRS: invalid CIDR %q: %w", part, err)
		}
		networks = append(networks, network)
	}
	return networks, nil
}

func loadHMACKey(path string) ([]byte, error) {
	if path == "" {
		return nil, fmt.Errorf("PIISSER_HMAC_KEY_FILE: HMAC key file is required")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("PIISSER_HMAC_KEY_FILE: %w", err)
	}
	trimmed := trimASCIIWhitespace(raw)
	decoded := make([]byte, base64.StdEncoding.DecodedLen(len(trimmed)))
	n, err := base64.StdEncoding.Decode(decoded, trimmed)
	if err != nil {
		return nil, fmt.Errorf("PIISSER_HMAC_KEY_FILE: decode base64: %w", err)
	}
	decoded = decoded[:n]
	if len(decoded) < 32 {
		return nil, fmt.Errorf("PIISSER_HMAC_KEY_FILE: key must be at least 32 bytes")
	}
	return decoded, nil
}

func trimASCIIWhitespace(value []byte) []byte {
	start := 0
	for start < len(value) && isASCIIWhitespace(value[start]) {
		start++
	}
	end := len(value)
	for end > start && isASCIIWhitespace(value[end-1]) {
		end--
	}
	return value[start:end]
}

func isASCIIWhitespace(b byte) bool {
	switch b {
	case ' ', '\t', '\n', '\r', '\v', '\f':
		return true
	default:
		return false
	}
}

func validateLimits(settings Settings) error {
	if settings.MaxInputBytes <= 0 {
		return fmt.Errorf("PIISSER_MAX_INPUT_BYTES: must be positive")
	}
	if settings.MultipartOverheadBytes < 0 {
		return fmt.Errorf("PIISSER_MULTIPART_OVERHEAD_BYTES: must be non-negative")
	}
	if settings.InferenceTimeout <= 0 {
		return fmt.Errorf("PIISSER_INFERENCE_TIMEOUT: must be positive")
	}
	if settings.InferenceReadyTimeout <= 0 {
		return fmt.Errorf("PIISSER_INFERENCE_READY_TIMEOUT: must be positive")
	}
	if settings.RequestsPerMinute <= 0 {
		return fmt.Errorf("PIISSER_REQUESTS_PER_MINUTE: must be positive")
	}
	if settings.RateBurst <= 0 {
		return fmt.Errorf("PIISSER_RATE_BURST: must be positive")
	}
	if settings.RateMaxEntries <= 0 {
		return fmt.Errorf("PIISSER_RATE_MAX_ENTRIES: must be positive")
	}
	if settings.RateEntryTTL <= 0 {
		return fmt.Errorf("PIISSER_RATE_ENTRY_TTL: must be positive")
	}
	if settings.MaxConcurrent <= 0 {
		return fmt.Errorf("PIISSER_MAX_CONCURRENT: must be positive")
	}
	if settings.MaxImageBytes <= 0 {
		return fmt.Errorf("PIISSER_MAX_IMAGE_BYTES: must be positive")
	}
	if settings.OCRTimeout <= 0 {
		return fmt.Errorf("PIISSER_OCR_TIMEOUT: must be positive")
	}
	if settings.ProfanityMinConfidence < 0 || settings.ProfanityMinConfidence > 1 {
		return fmt.Errorf("PIISSER_PROFANITY_MIN_CONFIDENCE: must be between 0 and 1")
	}
	if settings.RateBurst > settings.RateMaxEntries {
		return fmt.Errorf("invalid limit relationship: rate burst cannot exceed rate max entries")
	}
	return nil
}
