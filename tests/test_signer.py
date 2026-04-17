from bot.services.signer import KuCoinAuthSigner


def test_signer_headers_present():
    s = KuCoinAuthSigner("k", "secret", "pass", "2")
    h = s.sign("GET", "/api/v1/accounts", body=None, ts_ms=1700000000000)
    assert h["KC-API-KEY"] == "k"
    assert h["KC-API-KEY-VERSION"] == "2"
    assert h["KC-API-SIGN"]
    assert h["KC-API-PASSPHRASE"]
