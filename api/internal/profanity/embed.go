package profanity

import _ "embed"

//go:embed default.json
var defaultListJSON []byte

func DefaultList() ([]Entry, error) {
	return LoadList(defaultListJSON)
}
