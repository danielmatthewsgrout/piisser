package profanity

import (
	"testing"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

func TestLoadListHappyPath(t *testing.T) {
	entries, err := LoadList([]byte(`[
		{"word":"zzmild","severity":"mild"},
		{"word":"zzstrong","severity":"strong"}
	]`))
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 2 || entries[0].Severity != domain.SubTypeMild {
		t.Fatalf("%#v", entries)
	}
}

func TestLoadListRejectsDuplicatesAndBadSeverity(t *testing.T) {
	if _, err := LoadList([]byte(`[{"word":"zz","severity":"mild"},{"word":"zz","severity":"strong"}]`)); err == nil {
		t.Fatal("expected duplicate error")
	}
	if _, err := LoadList([]byte(`[{"word":"zz","severity":"nope"}]`)); err == nil {
		t.Fatal("expected severity error")
	}
	if _, err := LoadList([]byte(`[{"word":"zz1","severity":"mild"}]`)); err == nil {
		t.Fatal("expected non-letter error")
	}
}

func TestDefaultListLoads(t *testing.T) {
	entries, err := DefaultList()
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) == 0 {
		t.Fatal("expected seeded default list")
	}
}
