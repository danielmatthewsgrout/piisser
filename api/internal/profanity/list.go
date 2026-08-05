package profanity

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

type Entry struct {
	Word     string         `json:"word"`
	Severity domain.SubType `json:"severity"`
}

func LoadList(data []byte) ([]Entry, error) {
	if len(bytes.TrimSpace(data)) == 0 {
		return nil, nil
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var entries []Entry
	if err := dec.Decode(&entries); err != nil {
		return nil, err
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		if err == nil {
			return nil, fmt.Errorf("trailing JSON after word list")
		}
		return nil, fmt.Errorf("trailing JSON after word list: %w", err)
	}

	seen := make(map[string]struct{}, len(entries))
	out := make([]Entry, 0, len(entries))
	for i, entry := range entries {
		word := strings.ToLower(strings.TrimSpace(entry.Word))
		if word == "" {
			return nil, fmt.Errorf("entry %d: word is required", i)
		}
		for _, r := range word {
			if r < 'a' || r > 'z' {
				return nil, fmt.Errorf("entry %d: word must be ASCII letters only", i)
			}
		}
		switch entry.Severity {
		case domain.SubTypeMild, domain.SubTypeStrong, domain.SubTypeSlur:
		default:
			return nil, fmt.Errorf("entry %d: unsupported severity %q", i, entry.Severity)
		}
		if _, ok := seen[word]; ok {
			return nil, fmt.Errorf("duplicate word %q", word)
		}
		seen[word] = struct{}{}
		out = append(out, Entry{Word: word, Severity: entry.Severity})
	}
	return out, nil
}

func LoadListFile(path string) ([]Entry, error) {
	if path == "" {
		return nil, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	return LoadList(data)
}
