package profanity

import "testing"

func TestDamerauLevenshtein(t *testing.T) {
	if got := DamerauLevenshtein("fuck", "fuuck"); got != 1 {
		t.Fatalf("distance=%d", got)
	}
	if got := DamerauLevenshtein("fuck", "fcuk"); got != 1 {
		t.Fatalf("transposition distance=%d", got)
	}
	if got := DamerauLevenshtein("abcd", "abcd"); got != 0 {
		t.Fatalf("identical=%d", got)
	}
}

func TestMaxDistanceAndConfidence(t *testing.T) {
	if MaxDistance(3) != 0 || MaxDistance(4) != 1 || MaxDistance(6) != 1 || MaxDistance(8) != 2 {
		t.Fatalf("unexpected budgets")
	}
	if ConfidenceForDistance(0) != 1.0 || ConfidenceForDistance(1) != 0.85 {
		t.Fatalf("unexpected confidence")
	}
}
