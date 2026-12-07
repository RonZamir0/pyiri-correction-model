"""The download layer's curl config, which must survive Windows paths."""
from iricoeff import sources


def test_curl_config_values_are_escaped():
    # curl reads backslash as an escape inside double quotes: unescaped, this
    # path loses its separators and "\t" turns into a tab
    path = r"C:\Users\me\AppData\Local\Temp\tmpab\070.dat"
    assert sources._quote(path) == path.replace("\\", "\\\\")
    assert sources._quote('a"b') == 'a\\"b'
    assert sources._quote("https://example.org/x/070.dat") == "https://example.org/x/070.dat"
