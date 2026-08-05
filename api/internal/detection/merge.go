package detection

import (
	"sort"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

func Merge(candidates []domain.Candidate) []domain.Candidate {
	if len(candidates) == 0 {
		return nil
	}

	filtered := make([]domain.Candidate, 0, len(candidates))
	for _, c := range candidates {
		if c.Start < 0 || c.End < c.Start {
			continue
		}
		filtered = append(filtered, c)
	}
	if len(filtered) == 0 {
		return nil
	}

	filtered = collapseDuplicates(filtered)

	sort.SliceStable(filtered, func(i, j int) bool {
		return betterWinner(filtered[i], filtered[j])
	})

	selected := make([]domain.Candidate, 0, len(filtered))
	for _, c := range filtered {
		overlaps := false
		for _, s := range selected {
			if spansOverlap(c, s) {
				overlaps = true
				break
			}
		}
		if !overlaps {
			selected = append(selected, c)
		}
	}

	sort.SliceStable(selected, func(i, j int) bool {
		a, b := selected[i], selected[j]
		if a.Start != b.Start {
			return a.Start < b.Start
		}
		if a.End != b.End {
			return a.End < b.End
		}
		return a.SubType < b.SubType
	})
	return selected
}

func collapseDuplicates(candidates []domain.Candidate) []domain.Candidate {
	type key struct {
		Type    domain.EntityType
		SubType domain.SubType
		Start   int
		End     int
		Source  domain.Source
	}
	seen := make(map[key]domain.Candidate, len(candidates))
	order := make([]key, 0, len(candidates))
	for _, c := range candidates {
		k := key{Type: c.Type, SubType: c.SubType, Start: c.Start, End: c.End, Source: c.Source}
		if existing, ok := seen[k]; ok {
			if betterWinner(c, existing) {
				seen[k] = c
			}
			continue
		}
		seen[k] = c
		order = append(order, k)
	}
	out := make([]domain.Candidate, 0, len(order))
	for _, k := range order {
		out = append(out, seen[k])
	}
	return out
}

func typeRank(t domain.EntityType) int {
	switch t {
	case domain.EntityTypeSecret:
		return 2
	case domain.EntityTypePII:
		return 1
	default:
		return 0
	}
}

func betterWinner(a, b domain.Candidate) bool {
	aRegex := a.Source == domain.SourceRegex
	bRegex := b.Source == domain.SourceRegex
	if aRegex != bRegex {
		return aRegex
	}
	if ra, rb := typeRank(a.Type), typeRank(b.Type); ra != rb {
		return ra > rb
	}
	if a.Priority != b.Priority {
		return a.Priority > b.Priority
	}
	if a.Confidence != b.Confidence {
		return a.Confidence > b.Confidence
	}
	aLen := a.End - a.Start
	bLen := b.End - b.Start
	if aLen != bLen {
		return aLen > bLen
	}
	if a.SubType != b.SubType {
		return a.SubType < b.SubType
	}
	return a.Start < b.Start
}

func spansOverlap(a, b domain.Candidate) bool {
	return a.Start < b.End && b.Start < a.End
}
