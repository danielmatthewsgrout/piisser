package profanity

import "strings"

func IsSeparator(b byte) bool {
	switch b {
	case ' ', '\t', '\n', '\r', '-', '_', '.', '*', '#':
		return true
	default:
		return false
	}
}

func Normalize(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if IsSeparator(c) {
			continue
		}
		switch c {
		case '@':
			b.WriteByte('a')
		case '0':
			b.WriteByte('o')
		case '1':
			b.WriteByte('i')
		case '3':
			b.WriteByte('e')
		case '4':
			b.WriteByte('a')
		case '5', '$':
			b.WriteByte('s')
		default:
			if c >= 'A' && c <= 'Z' {
				b.WriteByte(c + ('a' - 'A'))
				continue
			}
			if c >= 'a' && c <= 'z' {
				b.WriteByte(c)
			}
		}
	}
	return b.String()
}
