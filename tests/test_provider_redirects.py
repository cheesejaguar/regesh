from unittest import TestCase
from urllib.request import HTTPRedirectHandler, Request

from regesh.providers import LocalChatModel


class ModelRedirectTests(TestCase):
    def setUp(self):
        model = LocalChatModel("https://model.invalid/v1", "fixture", api_key="")
        self.handler = next(handler for handler in model._opener.handlers if isinstance(handler, HTTPRedirectHandler))
        self.request = Request("https://model.invalid/v1/chat/completions", b"{}")

    def test_same_origin_uses_standard_redirect_behavior(self):
        target = "https://model.invalid:443/v1/canonical"
        result = self.handler.redirect_request(self.request, None, 303, "See Other", {}, target)
        self.assertEqual(result.full_url, target)

    def test_changed_origin_is_not_followed(self):
        for target in (
            "https://other.invalid/v1/canonical",
            "https://model.invalid:8443/v1/canonical",
            "http://model.invalid/v1/canonical",
        ):
            with self.subTest(target=target):
                self.assertIsNone(self.handler.redirect_request(self.request, None, 303, "See Other", {}, target))
