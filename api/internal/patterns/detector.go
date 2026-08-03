package patterns

import (
	_ "embed"
	"sort"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

//go:embed default.json
var defaultRulesJSON []byte

type Detector struct {
	rules []compiledRule
}

func LoadDefault() (*Detector, error) {
	return Load(defaultRulesJSON)
}

func (d *Detector) Find(input []byte) []domain.Candidate {
	if d == nil {
		return nil
	}
	candidates := make([]domain.Candidate, 0)
	for _, rule := range d.rules {
		indexes := rule.re.FindAllIndex(input, -1)
		for _, loc := range indexes {
			match := input[loc[0]:loc[1]]
			if !rule.validate(match) {
				continue
			}
			candidates = append(candidates, domain.Candidate{
				Type:       rule.typ,
				SubType:    rule.subType,
				Start:      loc[0],
				End:        loc[1],
				Source:     domain.SourceRegex,
				Priority:   rule.priority,
				Confidence: 1.0,
			})
		}
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		a, b := candidates[i], candidates[j]
		if a.Start != b.Start {
			return a.Start < b.Start
		}
		if a.End != b.End {
			return a.End < b.End
		}
		return a.SubType < b.SubType
	})
	return candidates
}
