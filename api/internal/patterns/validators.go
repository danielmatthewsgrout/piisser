package patterns

import (
	"net"
)

type validatorFunc func([]byte) bool

var validators = map[string]validatorFunc{
	"none": validateNone,
	"ip":   validateIP,
	"luhn": validateLuhn,
}

func validateNone([]byte) bool {
	return true
}

func validateIP(match []byte) bool {
	return net.ParseIP(string(match)) != nil
}

func validateLuhn(match []byte) bool {
	digits := make([]byte, 0, len(match))
	for _, b := range match {
		switch {
		case b >= '0' && b <= '9':
			digits = append(digits, b)
		case b == ' ' || b == '-':
			continue
		default:
			return false
		}
	}
	n := len(digits)
	if n < 13 || n > 19 {
		return false
	}
	sum := 0
	alt := false
	for i := n - 1; i >= 0; i-- {
		d := int(digits[i] - '0')
		if alt {
			d *= 2
			if d > 9 {
				d -= 9
			}
		}
		sum += d
		alt = !alt
	}
	return sum%10 == 0
}
