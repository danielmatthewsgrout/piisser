package ocr

import (
	"bytes"
	"strconv"
	"strings"

	"github.com/danielmatthewsgrout/piisser/api/internal/domain"
)

const (
	levelColumn = iota
	pageColumn
	blockColumn
	paragraphColumn
	lineColumn
	wordColumn
	leftColumn
	topColumn
	widthColumn
	heightColumn
	confidenceColumn
	textColumn
)

var expectedHeader = []string{
	"level", "page_num", "block_num", "par_num", "line_num", "word_num",
	"left", "top", "width", "height", "conf", "text",
}

func ParseTSV(tsv []byte) (Result, error) {
	rows := bytes.Split(bytes.TrimSuffix(tsv, []byte("\n")), []byte("\n"))
	if len(rows) == 0 || !headerMatches(rows[0]) {
		return Result{}, ErrInvalidTSV
	}

	var result Result
	currentLine := -1
	for _, row := range rows[1:] {
		fields := strings.Split(string(row), "\t")
		if len(fields) < len(expectedHeader) {
			return Result{}, ErrInvalidTSV
		}

		level, err := strconv.Atoi(fields[levelColumn])
		if err != nil {
			return Result{}, ErrInvalidTSV
		}
		if level != 5 || fields[textColumn] == "" {
			continue
		}
		confidence, err := strconv.Atoi(fields[confidenceColumn])
		if err != nil {
			return Result{}, ErrInvalidTSV
		}
		if confidence == -1 {
			continue
		}

		line, err := strconv.Atoi(fields[lineColumn])
		if err != nil {
			return Result{}, ErrInvalidTSV
		}
		box, err := parseBox(fields)
		if err != nil {
			return Result{}, ErrInvalidTSV
		}
		if len(result.Text) > 0 {
			if line > currentLine {
				result.Text = append(result.Text, '\n')
			} else {
				result.Text = append(result.Text, ' ')
			}
		}
		start := len(result.Text)
		result.Text = append(result.Text, fields[textColumn]...)
		result.Tokens = append(result.Tokens, Token{
			Text:  fields[textColumn],
			Start: start,
			End:   len(result.Text),
			Box:   box,
		})
		currentLine = line
	}
	return result, nil
}

func headerMatches(row []byte) bool {
	fields := strings.Split(string(row), "\t")
	if len(fields) != len(expectedHeader) {
		return false
	}
	for index, expected := range expectedHeader {
		if fields[index] != expected {
			return false
		}
	}
	return true
}

func parseBox(fields []string) (domain.Box, error) {
	values := []int{}
	for _, index := range []int{leftColumn, topColumn, widthColumn, heightColumn} {
		value, err := strconv.Atoi(fields[index])
		if err != nil {
			return domain.Box{}, err
		}
		values = append(values, value)
	}
	return domain.Box{X: values[0], Y: values[1], Width: values[2], Height: values[3]}, nil
}
