package config

import (
	"bytes"
	"encoding/base64"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestLoadUsesSecureDefaults(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	settings, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE": keyFile,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if settings.ListenAddress != ":8080" {
		t.Fatalf("unexpected listen address %q", settings.ListenAddress)
	}
	if settings.InferenceURL == nil || settings.InferenceURL.String() != "http://127.0.0.1:8091" {
		t.Fatalf("unexpected inference URL %#v", settings.InferenceURL)
	}
	if settings.MaxInputBytes != 1_048_576 {
		t.Fatalf("unexpected input limit %d", settings.MaxInputBytes)
	}
	if settings.MultipartOverheadBytes != 65_536 {
		t.Fatalf("unexpected multipart overhead %d", settings.MultipartOverheadBytes)
	}
	if settings.InferenceTimeout != 5*time.Second {
		t.Fatalf("unexpected timeout %s", settings.InferenceTimeout)
	}
	if settings.RequestsPerMinute != 60 || settings.RateBurst != 10 {
		t.Fatalf("unexpected rate settings: %#v", settings)
	}
	if settings.RateMaxEntries != 10_000 {
		t.Fatalf("unexpected rate max entries %d", settings.RateMaxEntries)
	}
	if settings.RateEntryTTL != 10*time.Minute {
		t.Fatalf("unexpected rate entry TTL %s", settings.RateEntryTTL)
	}
	if settings.MaxConcurrent != 32 {
		t.Fatalf("unexpected concurrency limit %d", settings.MaxConcurrent)
	}
	if len(settings.TrustedProxies) != 0 {
		t.Fatalf("unexpected trusted proxies %#v", settings.TrustedProxies)
	}
	if settings.PatternsFile != "" {
		t.Fatalf("unexpected patterns file %q", settings.PatternsFile)
	}
	if !bytes.Equal(settings.HMACKey, bytes.Repeat([]byte{1}, 32)) {
		t.Fatalf("unexpected HMAC key %#v", settings.HMACKey)
	}
}

func TestLoadRejectsNonLoopbackInferenceURL(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE": keyFile,
		"PIISSER_INFERENCE_URL": "http://10.0.0.8:8091",
	}))
	if err == nil || !strings.Contains(err.Error(), "loopback") {
		t.Fatalf("expected loopback error, got %v", err)
	}
}

func TestLoadRequiresHMACKeyFile(t *testing.T) {
	_, err := Load(env(map[string]string{}))
	if err == nil || !strings.Contains(err.Error(), "HMAC") {
		t.Fatalf("expected HMAC key file error, got %v", err)
	}
}

func TestLoadRejectsMissingHMACKeyFile(t *testing.T) {
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE": filepath.Join(t.TempDir(), "missing.key"),
	}))
	if err == nil {
		t.Fatal("expected missing key file error")
	}
}

func TestLoadRejectsShortHMACKey(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 31))
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE": keyFile,
	}))
	if err == nil || !strings.Contains(err.Error(), "32") {
		t.Fatalf("expected short key error, got %v", err)
	}
}

func TestLoadTrimsASCIIWhitespaceAroundHMACKey(t *testing.T) {
	raw := append([]byte(" \t\r\n"), base64.StdEncoding.EncodeToString(bytes.Repeat([]byte{2}, 32))...)
	raw = append(raw, []byte("\n\t ")...)
	keyFile := writeRawKeyFile(t, raw)
	settings, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE": keyFile,
	}))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(settings.HMACKey, bytes.Repeat([]byte{2}, 32)) {
		t.Fatalf("unexpected HMAC key %#v", settings.HMACKey)
	}
}

func TestLoadRejectsMalformedInteger(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE":   keyFile,
		"PIISSER_MAX_INPUT_BYTES": "not-an-int",
	}))
	if err == nil {
		t.Fatal("expected malformed integer error")
	}
}

func TestLoadRejectsMalformedDuration(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE":     keyFile,
		"PIISSER_INFERENCE_TIMEOUT": "forever",
	}))
	if err == nil {
		t.Fatal("expected malformed duration error")
	}
}

func TestLoadRejectsInferenceURLWithUserInfo(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE": keyFile,
		"PIISSER_INFERENCE_URL": "http://user:pass@127.0.0.1:8091",
	}))
	if err == nil || !strings.Contains(err.Error(), "user") {
		t.Fatalf("expected user info error, got %v", err)
	}
}

func TestLoadRejectsInferenceURLWithFragment(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE": keyFile,
		"PIISSER_INFERENCE_URL": "http://127.0.0.1:8091#frag",
	}))
	if err == nil || !strings.Contains(err.Error(), "fragment") {
		t.Fatalf("expected fragment error, got %v", err)
	}
}

func TestLoadRejectsNonHTTPInferenceURL(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE": keyFile,
		"PIISSER_INFERENCE_URL": "https://127.0.0.1:8091",
	}))
	if err == nil || !strings.Contains(err.Error(), "http") {
		t.Fatalf("expected http scheme error, got %v", err)
	}
}

func TestLoadRejectsInvalidCIDR(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE":       keyFile,
		"PIISSER_TRUSTED_PROXY_CIDRS": "10.0.0.0/33",
	}))
	if err == nil || !strings.Contains(err.Error(), "CIDR") {
		t.Fatalf("expected CIDR error, got %v", err)
	}
}

func TestLoadParsesTrustedProxyCIDRs(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	settings, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE":       keyFile,
		"PIISSER_TRUSTED_PROXY_CIDRS": "10.0.0.0/8, 192.168.1.0/24",
	}))
	if err != nil {
		t.Fatal(err)
	}
	if len(settings.TrustedProxies) != 2 {
		t.Fatalf("expected 2 proxies, got %d", len(settings.TrustedProxies))
	}
	assertContainsIP(t, settings.TrustedProxies[0], "10.1.2.3")
	assertContainsIP(t, settings.TrustedProxies[1], "192.168.1.50")
}

func TestImageOCRSettingsDefaults(t *testing.T) {
	settings, err := Load(envWithHMAC(t, map[string]string{}))
	if err != nil {
		t.Fatal(err)
	}
	if settings.MaxImageBytes != 10_485_760 {
		t.Fatalf("MaxImageBytes %d", settings.MaxImageBytes)
	}
	if settings.TesseractBin != "tesseract" {
		t.Fatalf("TesseractBin %q", settings.TesseractBin)
	}
	if settings.OCRTimeout != 10*time.Second {
		t.Fatalf("OCRTimeout %v", settings.OCRTimeout)
	}
}

func TestImageOCRSettingsRejectNonPositiveMaxImageBytes(t *testing.T) {
	_, err := Load(envWithHMAC(t, map[string]string{"PIISSER_MAX_IMAGE_BYTES": "0"}))
	if err == nil || !strings.Contains(err.Error(), "PIISSER_MAX_IMAGE_BYTES") {
		t.Fatalf("got %v", err)
	}
}

func TestLoadRejectsInvalidLimitRelationships(t *testing.T) {
	keyFile := writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	_, err := Load(env(map[string]string{
		"PIISSER_HMAC_KEY_FILE":    keyFile,
		"PIISSER_RATE_BURST":       "100",
		"PIISSER_RATE_MAX_ENTRIES": "10",
	}))
	if err == nil || !strings.Contains(err.Error(), "relationship") {
		t.Fatalf("expected limit relationship error, got %v", err)
	}
}

func env(values map[string]string) func(string) string {
	return func(key string) string {
		return values[key]
	}
}

func envWithHMAC(t *testing.T, values map[string]string) func(string) string {
	t.Helper()
	if values == nil {
		values = map[string]string{}
	}
	if _, ok := values["PIISSER_HMAC_KEY_FILE"]; !ok {
		values["PIISSER_HMAC_KEY_FILE"] = writeKeyFile(t, bytes.Repeat([]byte{1}, 32))
	}
	return env(values)
}

func writeKeyFile(t *testing.T, key []byte) string {
	t.Helper()
	return writeRawKeyFile(t, []byte(base64.StdEncoding.EncodeToString(key)))
}

func writeRawKeyFile(t *testing.T, raw []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "hmac.key")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func assertContainsIP(t *testing.T, network *net.IPNet, ip string) {
	t.Helper()
	parsed := net.ParseIP(ip)
	if parsed == nil || !network.Contains(parsed) {
		t.Fatalf("network %s does not contain %s", network, ip)
	}
}
