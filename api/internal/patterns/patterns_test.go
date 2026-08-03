package patterns

import (
	"strings"
	"testing"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

func TestLoadRejectsUnknownField(t *testing.T) {
	_, err := Load([]byte(`[
		{"name":"x","type":"pii","sub_type":"email","pattern":"x",
		"priority":1,"validator":"none","extra":true}
	]`))
	if err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("expected unknown field error, got %v", err)
	}
}

func TestLoadRejectsDuplicateNames(t *testing.T) {
	_, err := Load([]byte(`[
		{"name":"same","type":"pii","sub_type":"email","pattern":"a@b.co","priority":1,"validator":"none"},
		{"name":"same","type":"pii","sub_type":"phone","pattern":"1","priority":1,"validator":"none"}
	]`))
	if err == nil || !strings.Contains(err.Error(), "duplicate name") {
		t.Fatalf("expected duplicate name error, got %v", err)
	}
}

func TestLoadRejectsDuplicateTypeSubtypePairs(t *testing.T) {
	_, err := Load([]byte(`[
		{"name":"a","type":"pii","sub_type":"email","pattern":"a@b.co","priority":1,"validator":"none"},
		{"name":"b","type":"pii","sub_type":"email","pattern":"c@d.co","priority":1,"validator":"none"}
	]`))
	if err == nil || !strings.Contains(err.Error(), "duplicate type") {
		t.Fatalf("expected duplicate type/subtype error, got %v", err)
	}
}

func TestLoadRejectsUnsupportedPairs(t *testing.T) {
	_, err := Load([]byte(`[
		{"name":"person","type":"pii","sub_type":"person","pattern":"Ada","priority":1,"validator":"none"}
	]`))
	if err == nil || !strings.Contains(err.Error(), "unsupported") {
		t.Fatalf("expected unsupported pair error, got %v", err)
	}
}

func TestLoadRejectsInvalidRE2(t *testing.T) {
	_, err := Load([]byte(`[
		{"name":"bad","type":"pii","sub_type":"email","pattern":"(","priority":1,"validator":"none"}
	]`))
	if err == nil || !strings.Contains(err.Error(), "pattern") {
		t.Fatalf("expected invalid pattern error, got %v", err)
	}
}

func TestLoadRejectsUnsupportedValidator(t *testing.T) {
	_, err := Load([]byte(`[
		{"name":"x","type":"pii","sub_type":"email","pattern":"x","priority":1,"validator":"magic"}
	]`))
	if err == nil || !strings.Contains(err.Error(), "validator") {
		t.Fatalf("expected unsupported validator error, got %v", err)
	}
}

func TestLoadRejectsPriorityOutOfRange(t *testing.T) {
	_, err := Load([]byte(`[
		{"name":"x","type":"pii","sub_type":"email","pattern":"x","priority":1001,"validator":"none"}
	]`))
	if err == nil || !strings.Contains(err.Error(), "priority") {
		t.Fatalf("expected priority error, got %v", err)
	}
	_, err = Load([]byte(`[
		{"name":"x","type":"pii","sub_type":"email","pattern":"x","priority":-1,"validator":"none"}
	]`))
	if err == nil || !strings.Contains(err.Error(), "priority") {
		t.Fatalf("expected priority error, got %v", err)
	}
}

func TestLoadRejectsTrailingJSON(t *testing.T) {
	_, err := Load([]byte(`[{"name":"x","type":"pii","sub_type":"email","pattern":"x","priority":1,"validator":"none"}]{}`))
	if err == nil || !strings.Contains(err.Error(), "trailing") {
		t.Fatalf("expected trailing JSON error, got %v", err)
	}
}

func TestLoadRejectsEmptyPattern(t *testing.T) {
	_, err := Load([]byte(`[
		{"name":"x","type":"pii","sub_type":"email","pattern":"","priority":1,"validator":"none"}
	]`))
	if err == nil || !strings.Contains(err.Error(), "pattern") {
		t.Fatalf("expected empty pattern error, got %v", err)
	}
}

func TestPaymentCardRequiresLuhn(t *testing.T) {
	detector := mustDefaultDetector(t)
	valid := detector.Find([]byte("card 4111 1111 1111 1111 now"))
	assertCandidate(t, valid, domain.SubTypePaymentCard, 5, 24)
	invalid := detector.Find([]byte("card 4111 1111 1111 1112 now"))
	assertNoSubtype(t, invalid, domain.SubTypePaymentCard)
}

func TestDefaultDetectorFindsEntities(t *testing.T) {
	detector := mustDefaultDetector(t)
	tests := []struct {
		name    string
		input   string
		subType domain.SubType
		start   int
		end     int
	}{
		{"email", "reach me at ada@example.com please", domain.SubTypeEmail, 12, 27},
		{"phone", "call +1-415-555-2671 today", domain.SubTypePhone, 5, 20},
		{"ipv4", "host 192.0.2.10 online", domain.SubTypeIPAddress, 5, 15},
		{"ipv6", "host 2001:db8::1 online", domain.SubTypeIPAddress, 5, 16},
		{"api_aws", "key AKIAIOSFODNN7EXAMPLE here", domain.SubTypeAPISecret, 4, 24},
		{"api_github", "tok ghp_abcdefghijklmnopqrstuvwxyz0123456789 here", domain.SubTypeAPISecret, 4, 44},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := detector.Find([]byte(tt.input))
			assertCandidate(t, got, tt.subType, tt.start, tt.end)
		})
	}
}

func TestDefaultDetectorHardNegatives(t *testing.T) {
	detector := mustDefaultDetector(t)
	tests := []struct {
		name    string
		input   string
		subType domain.SubType
	}{
		{"not_email", "reach me at ada@example please", domain.SubTypeEmail},
		{"not_phone", "call extension 12 today", domain.SubTypePhone},
		{"bad_ipv4_octet", "host 999.999.999.999 online", domain.SubTypeIPAddress},
		{"not_ipv6", "host gggg:hhhh:iiii:jjjj:kkkk:llll:mmmm:nnnn online", domain.SubTypeIPAddress},
		{"bad_luhn", "card 4111 1111 1111 1112 now", domain.SubTypePaymentCard},
		{"not_api", "key AKIATOOSHORT here", domain.SubTypeAPISecret},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := detector.Find([]byte(tt.input))
			assertNoSubtype(t, got, tt.subType)
		})
	}
}

func TestFindCandidateMetadataAndSort(t *testing.T) {
	detector := mustDefaultDetector(t)
	input := []byte("ada@example.com and 192.0.2.1")
	got := detector.Find(input)
	if len(got) < 2 {
		t.Fatalf("expected at least 2 candidates, got %#v", got)
	}
	for i := 1; i < len(got); i++ {
		prev, cur := got[i-1], got[i]
		if prev.Start > cur.Start {
			t.Fatalf("unsorted by start: %#v", got)
		}
		if prev.Start == cur.Start && prev.End > cur.End {
			t.Fatalf("unsorted by end: %#v", got)
		}
		if prev.Start == cur.Start && prev.End == cur.End && prev.SubType > cur.SubType {
			t.Fatalf("unsorted by subtype: %#v", got)
		}
	}
	for _, c := range got {
		if c.Source != domain.SourceRegex {
			t.Fatalf("expected regex source, got %q", c.Source)
		}
		if c.Confidence != 1.0 {
			t.Fatalf("expected confidence 1.0, got %v", c.Confidence)
		}
		if c.Priority < 0 || c.Priority > 1000 {
			t.Fatalf("unexpected priority %d", c.Priority)
		}
	}
}

func TestDefaultPriorities(t *testing.T) {
	detector := mustDefaultDetector(t)
	cases := map[domain.SubType]int{
		domain.SubTypeEmail:       50,
		domain.SubTypePhone:       30,
		domain.SubTypeIPAddress:   60,
		domain.SubTypePaymentCard: 80,
		domain.SubTypeAPISecret:   90,
	}
	inputBySubtype := map[domain.SubType]string{
		domain.SubTypeEmail:       "a ada@example.com z",
		domain.SubTypePhone:       "a +1-415-555-2671 z",
		domain.SubTypeIPAddress:   "a 192.0.2.1 z",
		domain.SubTypePaymentCard: "a 4111111111111111 z",
		domain.SubTypeAPISecret:   "a AKIAIOSFODNN7EXAMPLE z",
	}
	for subType, want := range cases {
		got := detector.Find([]byte(inputBySubtype[subType]))
		found := false
		for _, c := range got {
			if c.SubType == subType {
				found = true
				if c.Priority != want {
					t.Fatalf("%s priority: got %d want %d", subType, c.Priority, want)
				}
				if subType == domain.SubTypeAPISecret && c.Type != domain.EntityTypeSecret {
					t.Fatalf("expected secret type for api_secret")
				}
				if subType != domain.SubTypeAPISecret && c.Type != domain.EntityTypePII {
					t.Fatalf("expected pii type for %s", subType)
				}
			}
		}
		if !found {
			t.Fatalf("missing candidate for %s in %#v", subType, got)
		}
	}
}

func mustDefaultDetector(t *testing.T) *Detector {
	t.Helper()
	detector, err := LoadDefault()
	if err != nil {
		t.Fatal(err)
	}
	return detector
}

func assertCandidate(t *testing.T, got []domain.Candidate, subType domain.SubType, start, end int) {
	t.Helper()
	for _, c := range got {
		if c.SubType == subType && c.Start == start && c.End == end {
			return
		}
	}
	t.Fatalf("missing candidate %s [%d,%d) in %#v", subType, start, end, got)
}

func assertNoSubtype(t *testing.T, got []domain.Candidate, subType domain.SubType) {
	t.Helper()
	for _, c := range got {
		if c.SubType == subType {
			t.Fatalf("unexpected %s candidate %#v", subType, c)
		}
	}
}
