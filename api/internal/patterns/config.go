package patterns

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"regexp"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

type Rule struct {
	Name      string            `json:"name"`
	Type      domain.EntityType `json:"type"`
	SubType   domain.SubType    `json:"sub_type"`
	Pattern   string            `json:"pattern"`
	Priority  int               `json:"priority"`
	Validator string            `json:"validator"`
}

type compiledRule struct {
	typ      domain.EntityType
	subType  domain.SubType
	priority int
	re       *regexp.Regexp
	validate validatorFunc
}

func Load(data []byte) (*Detector, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()

	var rules []Rule
	if err := dec.Decode(&rules); err != nil {
		return nil, err
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		if err == nil {
			return nil, fmt.Errorf("trailing JSON after rules")
		}
		return nil, fmt.Errorf("trailing JSON after rules: %w", err)
	}

	names := make(map[string]struct{}, len(rules))
	pairs := make(map[string]struct{}, len(rules))
	compiled := make([]compiledRule, 0, len(rules))

	for _, rule := range rules {
		if rule.Name == "" {
			return nil, fmt.Errorf("rule name is required")
		}
		if _, exists := names[rule.Name]; exists {
			return nil, fmt.Errorf("duplicate name %q", rule.Name)
		}
		names[rule.Name] = struct{}{}

		pairKey := string(rule.Type) + "/" + string(rule.SubType)
		if _, exists := pairs[pairKey]; exists {
			return nil, fmt.Errorf("duplicate type/subtype pair %s", pairKey)
		}
		pairs[pairKey] = struct{}{}

		if !supportedPair(rule.Type, rule.SubType) {
			return nil, fmt.Errorf("unsupported type/subtype pair %s", pairKey)
		}
		if rule.Pattern == "" {
			return nil, fmt.Errorf("pattern is required for rule %q", rule.Name)
		}
		if rule.Priority < 0 || rule.Priority > 1000 {
			return nil, fmt.Errorf("priority out of range for rule %q", rule.Name)
		}
		validate, ok := validators[rule.Validator]
		if !ok {
			return nil, fmt.Errorf("unsupported validator %q", rule.Validator)
		}
		re, err := regexp.Compile(rule.Pattern)
		if err != nil {
			return nil, fmt.Errorf("pattern for rule %q: %w", rule.Name, err)
		}
		compiled = append(compiled, compiledRule{
			typ:      rule.Type,
			subType:  rule.SubType,
			priority: rule.Priority,
			re:       re,
			validate: validate,
		})
	}

	return &Detector{rules: compiled}, nil
}

func supportedPair(typ domain.EntityType, subType domain.SubType) bool {
	switch typ {
	case domain.EntityTypePII:
		switch subType {
		case domain.SubTypeEmail, domain.SubTypePhone, domain.SubTypeIPAddress, domain.SubTypePaymentCard:
			return true
		}
	case domain.EntityTypeSecret:
		switch subType {
		case domain.SubTypeAPISecret:
			return true
		}
	}
	return false
}
