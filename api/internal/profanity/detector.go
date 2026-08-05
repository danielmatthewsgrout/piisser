package profanity

import (
	"unicode"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

const Priority = 20

type Detector struct {
	exact         map[string]domain.SubType
	words         []Entry
	minConfidence float64
}

func NewDetector(entries []Entry, minConfidence float64) *Detector {
	exact := make(map[string]domain.SubType, len(entries))
	words := make([]Entry, 0, len(entries))
	for _, entry := range entries {
		exact[entry.Word] = entry.Severity
		words = append(words, entry)
	}
	if minConfidence < 0 {
		minConfidence = 0
	}
	if minConfidence > 1 {
		minConfidence = 1
	}
	return &Detector{exact: exact, words: words, minConfidence: minConfidence}
}

func (d *Detector) Find(input []byte) []domain.Candidate {
	if d == nil || len(d.words) == 0 || len(input) == 0 {
		return nil
	}

	spans := candidateSpans(input)
	out := make([]domain.Candidate, 0)
	best := map[[2]int]domain.Candidate{}

	for _, span := range spans {
		raw := string(input[span.start:span.end])
		normalized := Normalize(raw)
		if normalized == "" {
			continue
		}
		severity, confidence, ok := d.match(normalized)
		if !ok || confidence < d.minConfidence {
			continue
		}
		key := [2]int{span.start, span.end}
		candidate := domain.Candidate{
			Type:       domain.EntityTypeProfanity,
			SubType:    severity,
			Start:      span.start,
			End:        span.end,
			Source:     domain.SourceWordlist,
			Priority:   Priority,
			Confidence: confidence,
		}
		if existing, exists := best[key]; exists {
			if existing.Confidence >= candidate.Confidence {
				continue
			}
		}
		best[key] = candidate
	}

	for _, candidate := range best {
		out = append(out, candidate)
	}
	return out
}

func (d *Detector) match(normalized string) (domain.SubType, float64, bool) {
	if severity, ok := d.exact[normalized]; ok {
		return severity, 1.0, true
	}
	bestDist := -1
	var bestSeverity domain.SubType
	bestLen := -1
	for _, entry := range d.words {
		budget := MaxDistance(len(entry.Word))
		if budget == 0 {
			continue
		}
		// Avoid matching much longer/shorter strings with loose distance.
		if abs(len(normalized)-len(entry.Word)) > budget {
			continue
		}
		dist := DamerauLevenshtein(normalized, entry.Word)
		if dist == 0 || dist > budget {
			continue
		}
		if bestDist < 0 || dist < bestDist || (dist == bestDist && len(entry.Word) > bestLen) {
			bestDist = dist
			bestSeverity = entry.Severity
			bestLen = len(entry.Word)
		}
	}
	if bestDist < 0 {
		return "", 0, false
	}
	return bestSeverity, ConfidenceForDistance(bestDist), true
}

type span struct {
	start int
	end   int
}

func candidateSpans(input []byte) []span {
	spans := make([]span, 0)
	n := len(input)

	// Whitespace-delimited tokens.
	start := -1
	flush := func(end int) {
		if start >= 0 && end > start {
			spans = append(spans, span{start: start, end: end})
		}
		start = -1
	}
	for i := 0; i < n; i++ {
		if unicode.IsSpace(rune(input[i])) || input[i] == 0 {
			flush(i)
			continue
		}
		if start < 0 {
			start = i
		}
	}
	flush(n)

	// Separator-collapsed letter runs: f-u-ck
	i := 0
	for i < n {
		for i < n && !isLetterOrLeet(input[i]) {
			i++
		}
		if i >= n {
			break
		}
		runStart := i
		lastLetter := i
		i++
		for i < n {
			b := input[i]
			if isLetterOrLeet(b) {
				lastLetter = i
				i++
				continue
			}
			if IsSeparator(b) || b == '@' {
				i++
				continue
			}
			break
		}
		end := lastLetter + 1
		if end-runStart >= 2 {
			spans = append(spans, span{start: runStart, end: end})
		}
	}

	return spans
}

func isLetterOrLeet(b byte) bool {
	switch b {
	case '0', '1', '3', '4', '5', '$':
		return true
	default:
		return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
	}
}

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}
