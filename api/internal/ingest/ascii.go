package ingest

func IsASCII(input []byte) bool {
	for _, value := range input {
		if value == '\t' || value == '\n' || value == '\r' {
			continue
		}
		if value < 0x20 || value > 0x7e {
			return false
		}
	}
	return true
}
