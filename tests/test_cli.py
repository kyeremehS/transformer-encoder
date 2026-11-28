import unittest
from unittest import mock

import torch

try:
    import main
    HAS_TORCHTEXT = True
except ModuleNotFoundError as error:
    if error.name != "torchtext":
        raise  # a genuine import error in main.py must not be silently skipped
    HAS_TORCHTEXT = False


@unittest.skipUnless(HAS_TORCHTEXT, "torchtext is not installed")
class CliNormalizationFlagsTest(unittest.TestCase):
    def test_default_respects_config(self):
        with mock.patch("sys.argv", ["main.py"]):
            args = main.parse_args()
        self.assertIsNone(args.use_dyt)

    def test_use_dyt_overrides_config(self):
        with mock.patch("sys.argv", ["main.py", "--use-dyt"]):
            args = main.parse_args()
        self.assertIs(args.use_dyt, True)

    def test_use_layernorm_overrides_config(self):
        with mock.patch("sys.argv", ["main.py", "--use-layernorm"]):
            args = main.parse_args()
        self.assertIs(args.use_dyt, False)

    def test_bare_invocation_resolves_to_config_value(self):
        with mock.patch("sys.argv", ["main.py"]):
            args = main.parse_args()
        resolved = main.resolve_config({"use_dyt": True, "epochs": 5}, args)
        self.assertIs(resolved["use_dyt"], True)
        self.assertEqual(resolved["epochs"], 5)

    def test_flags_override_config(self):
        with mock.patch("sys.argv", ["main.py", "--use-layernorm", "--epochs", "2"]):
            args = main.parse_args()
        resolved = main.resolve_config({"use_dyt": True, "epochs": 5}, args)
        self.assertIs(resolved["use_dyt"], False)
        self.assertEqual(resolved["epochs"], 2)

    def test_seed_everything_is_deterministic(self):
        torch.manual_seed(0)
        torch.rand(4)  # consume some RNG state first
        main.seed_everything(123)
        a = torch.rand(4)
        main.seed_everything(123)
        b = torch.rand(4)
        self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
