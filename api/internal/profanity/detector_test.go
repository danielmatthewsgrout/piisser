package profanity

import (
	"testing"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

func fixtureDetector(min float64) *Detector {
	return NewDetector([]Entry{
		{Word: "zzmild", Severity: domain.SubTypeMild},
		{Word: "zzstrong", Severity: domain.SubTypeStrong},
		{Word: "fuck", Severity: domain.SubTypeStrong},
	}, min)
}

func TestDetectorExactAndMasked(t *testing.T) {
	d := fixtureDetector(0.70)
	input := []byte("please zzmild and f-u-ck off")
	got := d.Find(input)
	if len(got) != 2 {
		t.Fatalf("got %#v", got)
	}
	bySub := map[domain.SubType]domain.Candidate{}
	for _, c := range got {
		bySub[c.SubType] = c
	}
	mild := bySub[domain.SubTypeMild]
	if string(input[mild.Start:mild.End]) != "zzmild" || mild.Confidence != 1.0 {
		t.Fatalf("mild %#v", mild)
	}
	strong := bySub[domain.SubTypeStrong]
	if string(input[strong.Start:strong.End]) != "f-u-ck" || strong.Confidence != 1.0 {
		t.Fatalf("strong %#v", strong)
	}
}

func TestDetectorFuzzyTypo(t *testing.T) {
	d := fixtureDetector(0.70)
	input := []byte("fuuck")
	got := d.Find(input)
	if len(got) != 1 || got[0].Confidence != 0.85 {
		t.Fatalf("%#v", got)
	}
}

func TestDetectorBelowThreshold(t *testing.T) {
	d := fixtureDetector(0.90)
	if got := d.Find([]byte("fuuck")); len(got) != 0 {
		t.Fatalf("expected miss, got %#v", got)
	}
}

func TestDetectorNoInsideWord(t *testing.T) {
	d := fixtureDetector(0.70)
	if got := d.Find([]byte("prezzmildpost")); len(got) != 0 {
		t.Fatalf("inside-word matched: %#v", got)
	}
}

func TestDefaultListDetectsMaskedMildTerm(t *testing.T) {
	entries, err := DefaultList()
	if err != nil {
		t.Fatal(err)
	}
	d := NewDetector(entries, 0.70)
	input := []byte("note d*amn marker")
	got := d.Find(input)
	if len(got) != 1 || got[0].SubType != domain.SubTypeMild {
		t.Fatalf("%#v", got)
	}
	if string(input[got[0].Start:got[0].End]) != "d*amn" {
		t.Fatalf("span %q", input[got[0].Start:got[0].End])
	}
}

func TestDetectorDoesNotFuzzyMatchRecordToRetard(t *testing.T) {
	d := NewDetector([]Entry{
		{Word: "retard", Severity: domain.SubTypeSlur},
	}, 0.70)
	if got := d.Find([]byte("Person gamma record: Ada")); len(got) != 0 {
		t.Fatalf("false positive: %#v", got)
	}
}

func TestDefaultListDoesNotFlagE2ERecordWording(t *testing.T) {
	entries, err := DefaultList()
	if err != nil {
		t.Fatal(err)
	}
	d := NewDetector(entries, 0.70)
	input := []byte("Person gamma record: Ada Lovelace. Address gamma record: 4 Northstar Lane.")
	got := d.Find(input)
	if len(got) != 0 {
		t.Fatalf("unexpected hits: %#v", got)
	}
}
