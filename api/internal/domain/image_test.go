package domain_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

func TestImageResponseJSONOmitsTextOffsetsAndValues(t *testing.T) {
	resp := domain.ImageResponse{
		OCRHash:        "aa",
		BytesProcessed: 4,
		ElapsedTimeMs:  1,
		DetectedEntities: []domain.ImageDetectedEntity{{
			Type:       domain.EntityTypePII,
			SubType:    domain.SubTypeEmail,
			EntityHash: "bb",
			Box:        domain.Box{X: 1, Y: 2, Width: 3, Height: 4},
		}},
	}
	raw, err := json.Marshal(resp)
	if err != nil {
		t.Fatal(err)
	}
	s := string(raw)
	for _, leak := range []string{`"start"`, `"end"`, "ada@", "plaintext"} {
		if strings.Contains(s, leak) {
			t.Fatalf("unexpected %q in %s", leak, s)
		}
	}
	if !strings.Contains(s, `"ocr_hash"`) || !strings.Contains(s, `"box"`) {
		t.Fatalf("missing fields: %s", s)
	}
}
