from app.utils.security import create_access_token, decode_token, hash_password, verify_password


def test_password_round_trip():
    h = hash_password("hunter2!")
    assert verify_password("hunter2!", h)
    assert not verify_password("wrong", h)


def test_jwt_round_trip():
    tok = create_access_token("user-1", {"email": "a@b.c"})
    decoded = decode_token(tok)
    assert decoded["sub"] == "user-1"
    assert decoded["email"] == "a@b.c"
