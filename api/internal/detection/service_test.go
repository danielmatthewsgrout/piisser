package detection

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
	"github.com/danielmatthewsgrout/piisser/api/internal/security"
)

func TestMergeCollapsesExactDuplicates(t *testing.T) {
	c := domain.Candidate{
		Type: domain.EntityTypePII, SubType: domain.SubTypeEmail,
		Start: 1, End: 5, Source: domain.SourceRegex, Priority: 50, Confidence: 1,
	}
	got := Merge([]domain.Candidate{c, c})
	if len(got) != 1 {
		t.Fatalf("got %d candidates, want 1: %#v", len(got), got)
	}
}

func TestMergePrefersRegexOverModel(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypePII, SubType: domain.SubTypePerson, Start: 5, End: 17, Source: domain.SourceModel, Confidence: 0.99},
		{Type: domain.EntityTypePII, SubType: domain.SubTypeEmail, Start: 8, End: 20, Source: domain.SourceRegex, Priority: 50, Confidence: 1},
	})
	if len(got) != 1 || got[0].SubType != domain.SubTypeEmail {
		t.Fatalf("unexpected merge: %#v", got)
	}
}

func TestMergePrefersPIIOverProfanity(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypeProfanity, SubType: domain.SubTypeMild, Start: 0, End: 8, Source: domain.SourceWordlist, Priority: 20, Confidence: 1},
		{Type: domain.EntityTypePII, SubType: domain.SubTypePerson, Start: 2, End: 10, Source: domain.SourceModel, Priority: 0, Confidence: 0.9},
	})
	if len(got) != 1 || got[0].Type != domain.EntityTypePII {
		t.Fatalf("unexpected merge: %#v", got)
	}
}

func TestMergePrefersLargerRegexPriority(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypePII, SubType: domain.SubTypePhone, Start: 0, End: 10, Source: domain.SourceRegex, Priority: 40, Confidence: 1},
		{Type: domain.EntityTypePII, SubType: domain.SubTypeEmail, Start: 5, End: 15, Source: domain.SourceRegex, Priority: 60, Confidence: 1},
	})
	if len(got) != 1 || got[0].SubType != domain.SubTypeEmail || got[0].Priority != 60 {
		t.Fatalf("unexpected merge: %#v", got)
	}
}

func TestMergePrefersLargerModelConfidence(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypePII, SubType: domain.SubTypePerson, Start: 0, End: 8, Source: domain.SourceModel, Confidence: 0.81},
		{Type: domain.EntityTypePII, SubType: domain.SubTypeAddress, Start: 4, End: 12, Source: domain.SourceModel, Confidence: 0.95},
	})
	if len(got) != 1 || got[0].SubType != domain.SubTypeAddress {
		t.Fatalf("unexpected merge: %#v", got)
	}
}

func TestMergePrefersLongerModelSpan(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypePII, SubType: domain.SubTypePerson, Start: 2, End: 6, Source: domain.SourceModel, Confidence: 0.9},
		{Type: domain.EntityTypePII, SubType: domain.SubTypeAddress, Start: 0, End: 10, Source: domain.SourceModel, Confidence: 0.9},
	})
	if len(got) != 1 || got[0].SubType != domain.SubTypeAddress || got[0].End-got[0].Start != 10 {
		t.Fatalf("unexpected merge: %#v", got)
	}
}

func TestMergePrefersSubtypeLexicalOrder(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypePII, SubType: domain.SubTypePerson, Start: 0, End: 5, Source: domain.SourceModel, Confidence: 0.9},
		{Type: domain.EntityTypePII, SubType: domain.SubTypeAddress, Start: 0, End: 5, Source: domain.SourceModel, Confidence: 0.9},
	})
	if len(got) != 1 || got[0].SubType != domain.SubTypeAddress {
		t.Fatalf("unexpected merge: %#v", got)
	}
}

func TestMergeKeepsAdjacentNonOverlappingSpans(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypePII, SubType: domain.SubTypeEmail, Start: 0, End: 5, Source: domain.SourceRegex, Priority: 50, Confidence: 1},
		{Type: domain.EntityTypePII, SubType: domain.SubTypePhone, Start: 5, End: 10, Source: domain.SourceRegex, Priority: 50, Confidence: 1},
	})
	if len(got) != 2 {
		t.Fatalf("got %d candidates, want 2: %#v", len(got), got)
	}
	if got[0].Start != 0 || got[1].Start != 5 {
		t.Fatalf("unexpected order: %#v", got)
	}
}

func TestMergeSortsDeterministically(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypePII, SubType: domain.SubTypePhone, Start: 20, End: 25, Source: domain.SourceRegex, Priority: 10, Confidence: 1},
		{Type: domain.EntityTypePII, SubType: domain.SubTypeEmail, Start: 0, End: 5, Source: domain.SourceRegex, Priority: 10, Confidence: 1},
		{Type: domain.EntityTypePII, SubType: domain.SubTypeIPAddress, Start: 10, End: 15, Source: domain.SourceRegex, Priority: 10, Confidence: 1},
	})
	if len(got) != 3 {
		t.Fatalf("got %d, want 3: %#v", len(got), got)
	}
	if got[0].Start != 0 || got[1].Start != 10 || got[2].Start != 20 {
		t.Fatalf("not sorted by start: %#v", got)
	}
}

func TestMergeDropsInvalidCandidates(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypePII, SubType: domain.SubTypeEmail, Start: -1, End: 5, Source: domain.SourceRegex, Priority: 50, Confidence: 1},
		{Type: domain.EntityTypePII, SubType: domain.SubTypePhone, Start: 8, End: 4, Source: domain.SourceRegex, Priority: 50, Confidence: 1},
		{Type: domain.EntityTypePII, SubType: domain.SubTypeEmail, Start: 0, End: 3, Source: domain.SourceRegex, Priority: 50, Confidence: 1},
	})
	if len(got) != 1 || got[0].Start != 0 || got[0].End != 3 {
		t.Fatalf("unexpected merge: %#v", got)
	}
}

func TestMergePrefersSmallerStartWhenTied(t *testing.T) {
	got := Merge([]domain.Candidate{
		{Type: domain.EntityTypePII, SubType: domain.SubTypePerson, Start: 5, End: 10, Source: domain.SourceModel, Confidence: 0.9},
		{Type: domain.EntityTypePII, SubType: domain.SubTypePerson, Start: 0, End: 5, Source: domain.SourceModel, Confidence: 0.9},
	})
	if len(got) != 2 {
		t.Fatalf("adjacent equal-length should both survive: %#v", got)
	}
	if got[0].Start != 0 || got[1].Start != 5 {
		t.Fatalf("unexpected order: %#v", got)
	}
}

type stubRegex struct {
	find func([]byte) []domain.Candidate
}

func (s stubRegex) Find(input []byte) []domain.Candidate {
	return s.find(input)
}

type stubModel struct {
	detect func(context.Context, []byte) ([]domain.Candidate, error)
}

func (s stubModel) Detect(ctx context.Context, input []byte) ([]domain.Candidate, error) {
	return s.detect(ctx, input)
}

func TestServiceRunsRegexBeforeModel(t *testing.T) {
	var order []string
	regex := stubRegex{find: func(input []byte) []domain.Candidate {
		order = append(order, "regex")
		return nil
	}}
	model := stubModel{detect: func(ctx context.Context, input []byte) ([]domain.Candidate, error) {
		order = append(order, "model")
		return nil, nil
	}}
	digester, err := security.NewDigester([]byte(strings.Repeat("k", 32)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(digester.Close)

	svc := NewService(regex, model, nil, digester)
	if _, err := svc.Detect(context.Background(), []byte("hello")); err != nil {
		t.Fatal(err)
	}
	if len(order) != 2 || order[0] != "regex" || order[1] != "model" {
		t.Fatalf("call order %#v, want [regex model]", order)
	}
}

func TestServiceFailsClosedOnModelError(t *testing.T) {
	marker := "PRIVATE-MARKER-7391"
	regex := stubRegex{find: func(input []byte) []domain.Candidate {
		return []domain.Candidate{{
			Type: domain.EntityTypePII, SubType: domain.SubTypeEmail,
			Start: 0, End: len(marker), Source: domain.SourceRegex, Priority: 50, Confidence: 1,
		}}
	}}
	modelErr := errors.New("inference boom")
	model := stubModel{detect: func(ctx context.Context, input []byte) ([]domain.Candidate, error) {
		return nil, modelErr
	}}
	digester, err := security.NewDigester([]byte(strings.Repeat("k", 32)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(digester.Close)

	svc := NewService(regex, model, nil, digester)
	resp, err := svc.Detect(context.Background(), []byte(marker))
	if !errors.Is(err, modelErr) {
		t.Fatalf("got err %v, want %v", err, modelErr)
	}
	if len(resp.DetectedEntities) != 0 || resp.InputHash != "" || resp.BytesProcessed != 0 {
		t.Fatalf("expected empty response on model error, got %#v", resp)
	}
}

func TestServiceDigestsExactRangesWithoutEntityValues(t *testing.T) {
	secret := "SECRET-TOKEN-XYZ"
	input := []byte("prefix " + secret + " suffix")
	start := len("prefix ")
	end := start + len(secret)

	regex := stubRegex{find: func(in []byte) []domain.Candidate {
		return []domain.Candidate{{
			Type: domain.EntityTypeSecret, SubType: domain.SubTypeAPISecret,
			Start: start, End: end, Source: domain.SourceRegex, Priority: 80, Confidence: 1,
		}}
	}}
	model := stubModel{detect: func(ctx context.Context, in []byte) ([]domain.Candidate, error) {
		return nil, nil
	}}
	digester, err := security.NewDigester([]byte(strings.Repeat("d", 32)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(digester.Close)

	svc := NewService(regex, model, nil, digester)
	resp, err := svc.Detect(context.Background(), input)
	if err != nil {
		t.Fatal(err)
	}
	if resp.BytesProcessed != len(input) {
		t.Fatalf("bytes_processed %d, want %d", resp.BytesProcessed, len(input))
	}
	if resp.InputHash != digester.Sum(input) {
		t.Fatalf("input_hash mismatch: %q", resp.InputHash)
	}
	if resp.ElapsedTimeMs != 0 {
		t.Fatalf("elapsed_time_ms should be zero for HTTP layer, got %d", resp.ElapsedTimeMs)
	}
	if len(resp.DetectedEntities) != 1 {
		t.Fatalf("entities %#v", resp.DetectedEntities)
	}
	ent := resp.DetectedEntities[0]
	if ent.EntityHash != digester.Sum(input[start:end]) {
		t.Fatalf("entity_hash mismatch: %q want %q", ent.EntityHash, digester.Sum(input[start:end]))
	}
	if ent.Start != start || ent.End != end {
		t.Fatalf("offsets %#v", ent)
	}

	raw, err := json.Marshal(resp)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), secret) {
		t.Fatalf("entity value leaked into JSON: %s", raw)
	}
}

func TestServiceOutputSortingStable(t *testing.T) {
	input := []byte("aaaaaaaaaaaaaaaaaaaa")
	regex := stubRegex{find: func(in []byte) []domain.Candidate {
		return []domain.Candidate{
			{Type: domain.EntityTypePII, SubType: domain.SubTypePhone, Start: 10, End: 14, Source: domain.SourceRegex, Priority: 10, Confidence: 1},
			{Type: domain.EntityTypePII, SubType: domain.SubTypeEmail, Start: 0, End: 4, Source: domain.SourceRegex, Priority: 10, Confidence: 1},
		}
	}}
	model := stubModel{detect: func(ctx context.Context, in []byte) ([]domain.Candidate, error) {
		return []domain.Candidate{
			{Type: domain.EntityTypePII, SubType: domain.SubTypePerson, Start: 5, End: 9, Source: domain.SourceModel, Confidence: 0.9},
		}, nil
	}}
	digester, err := security.NewDigester([]byte(strings.Repeat("s", 32)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(digester.Close)

	svc := NewService(regex, model, nil, digester)
	resp, err := svc.Detect(context.Background(), input)
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.DetectedEntities) != 3 {
		t.Fatalf("got %#v", resp.DetectedEntities)
	}
	if resp.DetectedEntities[0].Start != 0 || resp.DetectedEntities[1].Start != 5 || resp.DetectedEntities[2].Start != 10 {
		t.Fatalf("not sorted: %#v", resp.DetectedEntities)
	}
}
