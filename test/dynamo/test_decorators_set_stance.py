# Owner(s): ["module: dynamo"]
import typing
import unittest
from unittest.mock import patch

import torch
import torch._dynamo.testing
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_LINUX,
    IS_MACOS,
    parametrize,
    TEST_WITH_ASAN,
)
from torch.testing._internal.dynamo_pytree_test_utils import PytreeRegisteringTestCase


class SetStanceTests(PytreeRegisteringTestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_disable_under_eager_on_recompile_stance(self):
        # A disabled function honors the stance for its body: under
        # eager_on_recompile the stance callback is False (run-only), not fully
        # off. Pin that it still returns correct results.
        @torch._dynamo.disable
        def inner(x):
            return x + 1

        x = torch.randn(4)
        with torch.compiler.set_stance("eager_on_recompile"):
            self.assertEqual(inner(x), x + 1)
            self.assertEqual(inner(x), x + 1)

    @parametrize("stance", typing.get_args(torch._dynamo.eval_frame.StanceStr))
    def test_disable_installs_stance_callback(self, stance):
        # A disabled function runs with no callback (None), except under
        # eager_on_recompile, which runs cached compiled code (False).
        from torch._C._dynamo.eval_frame import get_eval_frame_callback

        @torch._dynamo.disable
        def callback_inside():
            return get_eval_frame_callback()

        with torch.compiler.set_stance(stance):
            expected = False if stance == "eager_on_recompile" else None
            self.assertIs(callback_inside(), expected)
        self.assertIsNone(callback_inside())

    def test_set_stance_rejects_invalid_stance(self):
        from torch._C._dynamo.eval_frame import get_eval_frame_callback

        @torch._dynamo.disable
        def callback_inside():
            return get_eval_frame_callback()

        stance: typing.Any = "forced_eager"
        with torch.compiler.set_stance("eager_on_recompile"):
            with self.assertRaisesRegex(RuntimeError, "invalid torch.compile stance"):
                torch.compiler.set_stance(stance)
            # The previous stance, and its callback, stay in place.
            eval_frame = torch._dynamo.eval_frame
            self.assertEqual(eval_frame._stance.stance, "eager_on_recompile")
            self.assertIs(callback_inside(), False)

    def test_compiled_graph_honors_eager_on_recompile_stance(self):
        # Compiled graphs use a C disable wrapper; it must run the graph under
        # the same callback as the Python disable() would for the stance.
        callbacks = []

        def backend(gm, example_inputs):
            def compiled_fn(*args):
                callbacks.append(torch._C._dynamo.eval_frame.get_eval_frame_callback())
                return gm(*args)

            return compiled_fn

        @torch.compile(backend=backend)
        def fn(x):
            return x + 1

        x = torch.randn(4)
        fn(x)
        with torch.compiler.set_stance("eager_on_recompile"):
            fn(x)
        fn(x)

        self.assertEqual(callbacks, [None, False, None])

    def test_set_stance_aot_eager_then_compile(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x, y, z):
            return x * y * z[0]

        with torch.compiler.set_stance("aot_eager_then_compile"):
            fn(2, torch.randn(2), {0: torch.randn(2)})
            fn(3, torch.randn(3), {0: torch.randn(3)})
            fn(4, torch.randn(4), {0: torch.randn(4)})

        # Would have been 4 without stance
        self.assertEqual(cnts.op_count, 2)

    @unittest.skipIf(
        IS_LINUX or IS_MACOS, "https://github.com/pytorch/pytorch/issues/148515"
    )
    def test_set_stance_eager_then_compile(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x, y, z):
            return x * y * z[0]

        with torch.compiler.set_stance("eager_then_compile"):
            fn(1, torch.randn(1), {0: torch.randn(1)})
            fn(2, torch.randn(2), {0: torch.randn(2)})
            fn(3, torch.randn(3), {0: torch.randn(3)})

        self.assertEqual(cnts.frame_count, 1)

    @unittest.skipIf(
        TEST_WITH_ASAN or IS_LINUX or IS_MACOS,
        "https://github.com/pytorch/pytorch/issues/148463",
    )
    def test_set_stance_eager_then_compile_with_graph_break(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x, y, z):
            y = torch.sin(y)
            torch._dynamo.graph_break()
            y = torch.cos(y)
            return x * y * z[0]

        with torch.compiler.set_stance("eager_then_compile"):
            fn(1, torch.randn(1), {0: torch.randn(1)})
            fn(2, torch.randn(2), {0: torch.randn(2)})
            fn(3, torch.randn(3), {0: torch.randn(3)})

        # frame count 2 since we added a graph break
        self.assertEqual(cnts.frame_count, 2)

    def test_set_stance_eager_then_compile_rank_change(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts, dynamic=True)
        def fn(x):
            return x + 1

        with torch.compiler.set_stance("eager_then_compile"):
            x1 = torch.randn(10)
            self.assertEqual(fn(x1), x1 + 1)
            x2 = torch.randn(10)
            self.assertEqual(fn(x2), x2 + 1)
            x3 = torch.randn(10, 10)
            self.assertEqual(fn(x3), x3 + 1)

        self.assertEqual(cnts.frame_count, 2)

    def test_set_stance_eager_then_compile_delayed_rank_change(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts, dynamic=True)
        def fn(x):
            return x + 1

        x1 = torch.randn(4)
        x2 = torch.randn(4)

        with torch.compiler.set_stance("eager_then_compile"):
            self.assertEqual(fn(x1), x1 + 1)
            self.assertEqual(fn(x2), x2 + 1)
            self.assertEqual(fn(x2), x2 + 1)
            x3 = torch.randn(2, 3, 4, 5)
            self.assertEqual(fn(x3), x3 + 1)

        self.assertEqual(cnts.frame_count, 2)

    @parametrize("stance", ["eager_then_compile", "aot_eager_then_compile"])
    @patch("torch._dynamo.eval_frame._EXAMPLE_INPUTS", None)
    def test_set_stance_delayed_compile_with_make_fx(self, stance):
        cnts = torch._dynamo.testing.CompileCounter()

        from torch.fx.experimental.proxy_tensor import make_fx

        def inner(a):
            return a + 1

        @torch.compile(backend=cnts)
        def fn(x):
            traced = make_fx(inner)(x)
            return traced(x)

        with torch.compiler.set_stance(stance):
            x1 = torch.randn(2, 2)
            self.assertEqual(fn(x1), x1 + 1)
            x2 = torch.randn(2, 2)
            self.assertEqual(fn(x2), x2 + 1)
            x3 = torch.randn(2, 2)
            self.assertEqual(fn(x3), x3 + 1)

        # Under aot_eager_then_compile, call 1 runs aot_eager and the two
        # graph-break resume frames share one co_firstlineno key; because
        # make_fx returns a fresh GraphModule each call, each call recompiles.
        expected_count = 1 if stance == "eager_then_compile" else 3
        self.assertEqual(cnts.frame_count, expected_count)

    @patch("torch._dynamo.eval_frame._EXAMPLE_INPUTS", None)
    def test_set_stance_eager_then_compile_flex_attention_fwd(self):
        from torch.nn.attention.flex_attention import flex_attention

        cnts = torch._dynamo.testing.CompileCounterWithBackend("eager")

        @torch.compile(backend=cnts)
        def fn(q, k, v):
            return flex_attention(q, k, v)

        with torch.compiler.set_stance("eager_then_compile"):
            for _ in range(3):
                q, k, v = (torch.randn(1, 2, 64, 16) for _ in range(3))
                out = fn(q, k, v)
                self.assertEqual(out.shape, (1, 2, 64, 16))

        self.assertEqual(cnts.frame_count, 1)

    def test_set_stance_force_eager(self):
        @torch.compile(backend="eager")
        def a(x):
            if torch._dynamo.is_compiling():
                return x + 1
            return x + 2

        @torch.compiler.set_stance("force_eager")
        def b(x):
            return a(x)

        def c(x):
            out0 = a(x)
            with torch.compiler.set_stance("force_eager"):
                out1 = a(x)
            return out0, out1, a(x)

        inp = torch.ones(3)
        # test that decorating b has no overall side effect
        self.assertEqual(a(inp), inp + 1)

        self.assertEqual(b(inp), inp + 2)
        self.assertEqual(c(inp), (inp + 1, inp + 2, inp + 1))

        torch.compiler.set_stance("force_eager")
        self.assertEqual(a(inp), inp + 2)
        torch.compiler.set_stance("default")
        self.assertEqual(a(inp), inp + 1)

    def test_set_stance_eager_on_recompile(self):
        @torch.compile(backend="eager", dynamic=False)
        def a(x, n):
            if torch._dynamo.is_compiling():
                return x + n + 1
            return x + n + 2

        inp = torch.ones(3)
        out1 = a(inp, 1)
        with torch.compiler.set_stance("eager_on_recompile"):
            out2 = a(inp, 1)
            out3 = a(inp, 2)

        self.assertEqual(out1, inp + 2)
        self.assertEqual(out2, inp + 2)
        self.assertEqual(out3, inp + 4)

    def test_set_stance_fail_on_recompile(self):
        @torch.compile(backend="eager", dynamic=False)
        def a(x, n):
            if torch._dynamo.is_compiling():
                return x + n + 1
            return x + n + 2

        inp = torch.ones(3)
        out1 = a(inp, 1)
        with torch.compiler.set_stance("fail_on_recompile"):
            out2 = a(inp, 1)
            with self.assertRaisesRegex(RuntimeError, "fail_on_recompile"):
                a(inp, 2)

        self.assertEqual(out1, inp + 2)
        self.assertEqual(out2, inp + 2)

    def test_set_stance_fail_on_recompile_with_disable(self):
        @torch.compiler.disable
        def inner(x):
            return x

        @torch.compile(backend="eager")
        def f(x):
            return inner(x)

        f(torch.randn(3, 3))
        # should not raise error
        with torch.compiler.set_stance("fail_on_recompile"):
            f(torch.randn(3, 3))

    def test_set_stance_fail_on_recompile_with_nonrecursive_disable(self):
        scale = [1]

        def inner(x):
            return x * scale[0]

        @torch._dynamo.disable(recursive=False)
        def skipped(x):
            return inner(x.cos())

        @torch.compile(backend="eager")
        def f(x):
            return skipped(x.sin())

        x = torch.randn(3)
        f(x)
        with torch.compiler.set_stance("fail_on_recompile"):
            self.assertEqual(f(x), x.sin().cos())
            scale[0] = 2
            with self.assertRaisesRegex(RuntimeError, "function name: 'inner'"):
                f(x)

    def test_set_stance_forbid_in_graph(self):
        @torch.compiler.set_stance("force_eager")
        def a(x):
            return x + 1

        @torch.compile(backend="eager")
        def b(x):
            return a(x)

        with self.assertRaisesRegex(
            AssertionError, "Attempt to trace forbidden callable"
        ):
            b(torch.ones(3))

        @torch.compile(backend="eager")
        def c(x):
            with torch.compiler.set_stance("force_eager"):
                return x + 1

        with self.assertRaisesRegex(
            AssertionError, "Attempt to trace forbidden callable"
        ):
            c(torch.ones(3))

        @torch.compile(backend="eager")
        @torch.compiler.set_stance("force_eager")
        def d(x):
            return x + 1

        with self.assertRaisesRegex(
            AssertionError, "Attempt to trace forbidden callable"
        ):
            d(torch.ones(3))

        @torch.compile(backend="eager")
        def e(x):
            with torch._dynamo.set_stance("force_eager"):
                return x + 1

        with self.assertRaisesRegex(
            AssertionError, "Attempt to trace forbidden callable"
        ):
            e(torch.ones(3))

        @torch.compile(backend="eager")
        def f(x):
            torch._dynamo.eval_frame._set_stance("force_eager")
            return x + 1

        with self.assertRaisesRegex(
            AssertionError, "Attempt to trace forbidden callable"
        ):
            f(torch.ones(3))

        @torch.compile(backend="eager")
        def g(x):
            torch._dynamo.skip_frame()
            # NOTE: torch._dynamo.is_compiling() will get traced
            # and return true. torch.compiler.is_compiling() is skipped
            # and will return false.
            if torch.compiler.is_compiling():
                raise RuntimeError("Expect this frame to be skipped")
            # should not be traced, but eval frame callback is still set
            with torch.compiler.set_stance("force_eager"):
                return x + 1

        with self.assertRaisesRegex(RuntimeError, "set_stance in a torch.compile"):
            g(torch.ones(3))

    def test_set_stance_force_backend(self):
        @torch.compile  # noqa: UNSPECIFIED_BACKEND
        def a(x):
            return x + 1

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compiler.set_stance("default", force_backend=cnts)
        def b(x):
            return a(x)

        b(torch.ones(3))

        self.assertEqual(cnts.frame_count, 1)

        @torch.compiler.set_stance("default", force_backend="eager")
        def c(x):
            return a(x)

        # just make sure this doesn't crash
        c(torch.ones(3))

        with self.assertRaisesRegex(RuntimeError, "force_backend"):

            @torch.compiler.set_stance("force_eager", force_backend="eager")
            def d(x):
                pass

    def test_set_stance_force_backend_with_disable(self):
        @torch.compiler.disable
        def inner(x):
            return x

        @torch.compile(backend="eager")
        def f(x):
            return inner(x)

        f(torch.randn(3, 3))

        def fail_backend(gm, ex):
            raise RuntimeError("fail!")

        # should not raise error
        with torch.compiler.set_stance("default", force_backend=fail_backend):
            f(torch.randn(3, 3))


instantiate_parametrized_tests(SetStanceTests)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
