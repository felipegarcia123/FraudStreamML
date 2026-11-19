def test_package_can_be_imported() -> None:
    import fraudstream_ml

    assert fraudstream_ml.__doc__ == "FraudStream ML package."
