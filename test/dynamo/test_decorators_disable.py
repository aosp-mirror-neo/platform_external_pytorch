# Owner(s): ["module: dynamo"]
import functools
import linecache
import traceback

import torch
import torch._dynamo.testing
from torch.testing._internal.common_utils import HardwareClassification, skipIfWindows
from torch.testing._internal.dynamo_pytree_test_utils import PytreeRegisteringTestCase


class DisableTests(PytreeRegisteringTestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_disable_for_custom_op(self):
        import torch.library

        with torch.library._scoped_library("foo", "DEF") as foo:
            foo.define("custom(Tensor self) -> Tensor")

            # Dynamic shape data dependent operator. For static shape compilation, Dynamo
            # should graph break on it. But, the meta kernel is not implemented properly.
            @torch.library.impl(foo, "custom", "CPU")
            def foo_cpu(x):
                return x.nonzero()

            # Disallow does not work because of extra python frames with torch.library python API
            orig_custom = torch.ops.foo.custom
            try:
                torch.ops.foo.custom = torch._dynamo.disable(torch.ops.foo.custom)

                def fn(x):
                    a = torch.nn.functional.relu(x)
                    b = torch.ops.foo.custom(a)
                    c = torch.cos(b)
                    return c

                x = torch.randint(2, (100,))
                ref = fn(x)

                cnts = torch._dynamo.testing.CompileCounter()
                opt_fn = torch.compile(fn, backend=cnts)
                res = opt_fn(x)
                self.assertEqual(cnts.frame_count, 2)
                self.assertEqual(ref, res)
            finally:
                torch.ops.foo.custom = orig_custom

    def test_disable_not_traced_and_correct(self):
        # disable must keep Dynamo from tracing into the function while still
        # returning correct results (exercises the non-export hot path).
        @torch._dynamo.disable
        def inner(x):
            return x + 1

        def fn(x):
            return torch.cos(inner(torch.sin(x)))

        x = torch.randn(4)
        ref = fn(x)

        cnts = torch._dynamo.testing.CompileCounter()
        res = torch.compile(fn, backend=cnts)(x)
        self.assertEqual(ref, res)
        # inner is disabled -> graph break around it -> two compiled frames.
        self.assertEqual(cnts.frame_count, 2)

    def test_disable_wrapper_frames_are_eval_frame_frames(self):
        # Stack-trace filters drop eval_frame.py's frames, so they must drop the
        # generated wrapper's frames too.
        @torch._dynamo.disable
        def f():
            raise ValueError

        # Not assertRaises, which drops the traceback.
        try:
            f()
        except ValueError as e:
            wrapper_frame = traceback.extract_tb(e.__traceback__)[-2]
        else:
            self.fail("f() didn't raise")
        eval_frame = torch._dynamo.eval_frame
        self.assertEqual(wrapper_frame.filename, eval_frame.__file__)
        # The template's last call of fn, the one outside export.
        lines = eval_frame._DISABLE_WRAPPER_TEMPLATE.splitlines()
        call = max(i for i, line in enumerate(lines) if "return _dynamo_fn(" in line)
        self.assertEqual(
            wrapper_frame.lineno, eval_frame._DISABLE_WRAPPER_TEMPLATE_LINE + call
        )
        # Read from eval_frame.py itself, so it's there at that line. Unstripped:
        # the template has two such lines, indented differently.
        source = linecache.getline(wrapper_frame.filename, wrapper_frame.lineno)
        self.assertEqual(source.rstrip("\n"), lines[call])

    def test_compiled_graph_module_runs_hooks(self):
        # A backend may return an nn.Module; disable() must still call it via
        # Module.__call__ so its hooks run.
        hook_calls = []

        def backend(gm, example_inputs):
            gm.register_forward_hook(lambda *args: hook_calls.append(1))
            return gm

        @torch.compile(backend=backend)
        def fn(x):
            return x + 1

        fn(torch.randn(4))
        fn(torch.randn(4))

        self.assertEqual(len(hook_calls), 2)

    def test_compiled_graph_wrapped_module_runs_hooks(self):
        # Same as above, but the backend returns a non-Module wrapper around a
        # Module whose forward does not go through __call__.
        hook_calls = []

        class Inner(torch.nn.Module):
            def __init__(self, gm):
                super().__init__()
                self.gm = gm

            def forward(self, *args):
                return self.gm.forward(*args)

        def backend(gm, example_inputs):
            inner = Inner(gm)
            inner.register_forward_hook(lambda *args: hook_calls.append(1))
            return torch._dynamo.disable(inner, recursive=False)

        @torch.compile(backend=backend)
        def fn(x):
            return x + 1

        fn(torch.randn(4))
        fn(torch.randn(4))

        self.assertEqual(len(hook_calls), 2)

    def test_disable_ignores_outer_wraps(self):
        def orig_inner():
            pass

        def inner():
            pass

        inner._torchdynamo_orig_callable = orig_inner

        @functools.wraps(inner)
        def wrapper():
            raise AssertionError("wrapper called")

        # This behavior is not ideal, but supporting it would add overhead
        # to callsites of eval_frame.innermost_fn. A warning would also be very noisy.
        torch._dynamo.disable(fn=wrapper, recursive=True)

    def test_disable_nn_modules_forward_hook(self):
        class SimpleLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer0 = torch.nn.Linear(4, 4)

            def forward(self, inp):
                return self.layer0(torch.sigmoid(inp))

        class SimpleModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer0 = SimpleLinear()
                self.layer1 = torch.nn.Linear(4, 4)

            def forward(self, inp):
                z = self.layer0(torch.sin(inp))
                return self.layer1(z)

        def hook(module, args):
            inp = args[0].sigmoid()
            return (inp,)

        model = SimpleModel()
        model.layer0.register_forward_pre_hook(hook)

        # Disable my monkeypatching
        model.layer0 = torch._dynamo.disable(model.layer0)

        cnts = torch._dynamo.testing.CompileCounterWithBackend("eager")
        opt_model = torch.compile(model, backend=cnts)
        opt_model(torch.randn(4))

        # check for no graph break
        self.assertEqual(cnts.frame_count, 2)

        gm0 = cnts.graphs[0]
        # Check that the first graph has sin node, and no sigmoid
        self.assertTrue(any(node.target is torch.sin for node in gm0.graph.nodes))
        self.assertTrue(
            all(node.target is not torch.sigmoid for node in gm0.graph.nodes)
        )

        gm1 = cnts.graphs[1]
        # Check that the first graph does not have sigmoid. sigmoid is used in
        # both hook and disabled module.
        self.assertTrue(
            all(node.target is not torch.sigmoid for node in gm1.graph.nodes)
        )

    def test_disable_nn_module_with_class_decorator(self):
        cnts = torch._dynamo.testing.CompileCounterWithBackend("eager")

        @torch._dynamo.disable
        class SimpleLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer0 = torch.nn.Linear(4, 4)

            def forward(self, inp):
                return self.layer0(torch.sigmoid(inp))

        @torch.compile(backend=cnts)
        class SimpleModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer0 = SimpleLinear()
                self.layer1 = torch.nn.Linear(4, 4)

            def forward(self, inp):
                z = self.layer0(torch.sin(inp))
                return self.layer1(z)

        def hook(module, args):
            inp = args[0].sigmoid()
            return (inp,)

        model = SimpleModel()
        model.layer0.register_forward_pre_hook(hook)

        model(torch.randn(4))

        # check for no graph break
        self.assertEqual(cnts.frame_count, 2)

        gm0 = cnts.graphs[0]
        # Check that the first graph has sin node, and no sigmoid
        self.assertTrue(any(node.target is torch.sin for node in gm0.graph.nodes))
        self.assertTrue(
            all(node.target is not torch.sigmoid for node in gm0.graph.nodes)
        )

        gm1 = cnts.graphs[1]
        # Check that the first graph does not have sigmoid. sigmoid is used in
        # both hook and disabled module.
        self.assertTrue(
            all(node.target is not torch.sigmoid for node in gm1.graph.nodes)
        )

    @skipIfWindows(
        msg="TODO: (xuhancn), confirm if torch.compiler.disable work on Windows."
    )
    def test_disable_recursive_false(self):
        def fn2(x):
            return x + 1

        @torch._dynamo.disable(recursive=False)
        def fn1(x):
            if torch.compiler.is_compiling():
                raise RuntimeError("bad")
            x = x.sigmoid()
            return fn2(x.cos())

        def fn(x):
            return fn1(x.tan())

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch.compile(fn, backend=cnts)
        opt_fn(torch.randn(4))
        self.assertEqual(cnts.frame_count, 2)

        # test that applying disable nonrecursive doesn't modify the original function
        def fn3(x):
            if torch.compiler.is_compiling():
                return x - 1
            return fn2(x) + 2

        @torch.compile(backend=cnts)
        def outer(f, x):
            return f(x)

        inp = torch.ones(3)
        fn3_disabled = torch._dynamo.disable(fn3, recursive=False)

        torch._dynamo.reset()

        cnts.clear()
        res = outer(fn3, inp)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(res, inp - 1)

        cnts.clear()
        res = outer(fn3_disabled, inp)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(res, inp + 3)

        torch._dynamo.reset()

        cnts.clear()
        res = outer(fn3_disabled, inp)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(res, inp + 3)

        cnts.clear()
        res = outer(fn3, inp)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(res, inp - 1)

        # directly compiling a disabled function should result in a compile
        torch._dynamo.reset()
        cnts.clear()
        res = torch.compile(fn3_disabled, backend=cnts)(inp)
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(res, inp - 1)

    def test_disable_recursive_false_weird(self):
        from torch._dynamo.types import FrameAction, FrameExecStrategy

        # test the case where the next invocation of the function is
        # manually skipped
        def fn(x):
            if torch.compiler.is_compiling():
                return x - 1
            return x + 1

        fn_disabled = torch._dynamo.disable(fn, recursive=False)

        torch._dynamo.eval_frame.set_code_exec_strategy(
            fn.__code__, FrameExecStrategy(FrameAction.SKIP, FrameAction.DEFAULT)
        )

        @torch.compile(backend="eager")
        def outer(fn, x):
            return fn(x)

        inp = torch.ones(3)
        self.assertEqual(outer(fn_disabled, inp), inp + 1)

        torch._dynamo.eval_frame.set_code_exec_strategy(
            fn.__code__, FrameExecStrategy(FrameAction.DEFAULT, FrameAction.DEFAULT)
        )

        self.assertEqual(torch.compile(fn, backend="eager")(inp), inp - 1)

    def test_torch_guards_stack_frame_register_inlining_partially_disable(self):
        y = torch.nn.Parameter(torch.tensor([0.25, 0.25]))
        x = torch.tensor([0.5, 0.5])

        class encoder(torch.nn.Module):
            def __init__(self, y):
                super().__init__()
                self.register_parameter("param", y)

            @torch._dynamo.disable
            def helper_disabled(self, x, y):
                return x.sin() * y.cos()

            def helper(self, x, y):
                return x * y

            def forward(self, a, *args):
                x = a + a
                return self.helper(x, self.param) + self.helper_disabled(x, self.param)

        e = encoder(y)

        cnt = torch._dynamo.testing.CompileCounter()
        torch.compile(e, backend=cnt)(x)

        # first frame is before disable, second frame is after disable
        self.assertEqual(cnt.frame_count, 2)
        self.assertEqual(cnt.op_count, 3)

    def test_disable_recursive_flags(self):
        class SimpleLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer0 = torch.nn.Linear(4, 4)

            def forward(self, inp):
                return self.layer0(torch.sigmoid(inp))

        class SimpleModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer0 = SimpleLinear()
                self.layer1 = torch.nn.Linear(4, 4)

            def forward(self, inp):
                z = self.layer0(torch.sin(inp))
                return self.layer1(z)

        for recursive_flag in [True, False]:
            model = SimpleModel()
            other_model = SimpleModel()

            model.forward = torch._dynamo.disable(
                model.forward,
                recursive=recursive_flag,
            )
            self.assertEqual(
                torch._dynamo.is_dynamo_disable_recursive(model.forward),
                recursive_flag,
            )

            other_model = torch._dynamo.disable(other_model, recursive=recursive_flag)
            self.assertEqual(
                torch._dynamo.is_dynamo_disable_recursive(
                    other_model.forward
                    if isinstance(other_model, torch.nn.Module)
                    else other_model
                ),
                recursive_flag,
            )

            # check the model is compilable
            torch.compile(model, backend="eager")
            torch.compile(other_model, backend="eager")

    def test_disable_class_and_instance_method(self):
        # Test that decorating a method at class definition time and then
        # re-decorating the instance method works correctly. This tests the
        # fix in innermost_fn that stops unwrapping when hitting a bound method.
        from torch._dynamo.eval_frame import innermost_fn

        class Foo:
            def run(self, a, b, c):
                return self.work(a, b, c)

            @torch._dynamo.disable
            def work(self, a, b, c):
                return a + b - c

        foo = Foo()
        # Re-decorate the instance method
        foo.work = torch._dynamo.disable(foo.work)

        a = torch.randint(0, 10, (10,))
        b = torch.randint(0, 10, (10,))
        c = torch.randint(0, 10, (10,))

        # Should work without error - self should be correctly bound
        result = foo.run(a, b, c)
        self.assertEqual(result, a + b - c)

        # Also test nested disable on instance methods
        foo2 = Foo()
        foo2.work = torch._dynamo.disable(torch._dynamo.disable(foo2.work))
        result2 = foo2.run(a, b, c)
        self.assertEqual(result2, a + b - c)

        # Test innermost_fn shortcut behavior for unbound methods
        # disable(disable(Foo.method)) should unwrap to the original function
        class Bar:
            def method(self, x):
                return x + 1

        bar = Bar()
        bound_method = bar.method

        original_method = Bar.method
        disabled_once = torch._dynamo.disable(Bar.method)
        disabled_twice = torch._dynamo.disable(disabled_once)
        # innermost_fn should find the original unbound method
        self.assertIs(innermost_fn(disabled_twice), original_method)
        self.assertIs(innermost_fn(disabled_once), original_method)

        # Test innermost_fn shortcut behavior for bound methods
        # disable(disable(obj.method)) should stop at the bound method
        # innermost_fn should return the bound method itself, not unwrap it
        self.assertIs(innermost_fn(bound_method), bound_method)
        # Wrapping a bound method should also preserve the binding
        disabled_bound = torch._dynamo.disable(bound_method)
        self.assertIs(innermost_fn(disabled_bound), bound_method)

    def test_disable_functools_wraps(self):
        # Test that functools.wraps copying _torchdynamo_orig_callable doesn't
        # cause innermost_fn to bypass the outer wrapper. This tests the fix
        # using _torchdynamo_wrapper_id to verify the attribute was set by our
        # decorator, not copied by functools.wraps.
        from torch._dynamo.eval_frame import innermost_fn

        @torch._dynamo.disable
        def inner_fn(x):
            return x + 1

        # Outer wrapper uses functools.wraps which copies _torchdynamo_orig_callable
        @functools.wraps(inner_fn)
        def outer_wrapper(x):
            return inner_fn(x) * 2

        # innermost_fn should NOT follow the copied _torchdynamo_orig_callable
        # because _torchdynamo_wrapper_id won't match
        self.assertIs(innermost_fn(outer_wrapper), outer_wrapper)

        # Applying disable to outer_wrapper should wrap outer_wrapper, not inner_fn
        disabled_outer = torch._dynamo.disable(outer_wrapper)

        x = torch.tensor([1.0, 2.0, 3.0])
        expected = outer_wrapper(x)  # (x+1)*2 = [4, 6, 8]
        actual = disabled_outer(x)
        self.assertEqual(expected, actual)

    def test_dynamo_disable_annotations(self):
        class SimpleModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buffer", torch.rand(2, 2))

            @torch._dynamo.disable()
            def f1(self, x) -> torch.Tensor:
                return x + self.buffer + 1

            @torch._dynamo.disable()
            def f2(self, x) -> torch.Tensor:
                return x + self.buffer + 2

            def forward(self, x) -> torch.Tensor:
                return self.f1(x) + self.f2(x)

        model = SimpleModel()
        inp = torch.rand(2, 2)
        with torch.fx.traceback.preserve_node_meta():
            exported_model = torch.export.export(model, (inp,))
        graph = exported_model.graph_module.graph
        found_f1 = False
        found_f2 = False
        for node in graph.nodes:
            if "custom" in node.meta:
                if "_torchdynamo_disable_method" in node.meta["custom"]:
                    if node.meta["custom"]["_torchdynamo_disable_method"] == "f1":
                        found_f1 = True
                    elif node.meta["custom"]["_torchdynamo_disable_method"] == "f2":
                        found_f2 = True
        self.assertTrue(found_f1)
        self.assertTrue(found_f2)
        model.forward = torch._dynamo.disable(model.forward, recursive=False)
        with self.assertRaises(RuntimeError):
            exported_model = torch.export.export(model, (inp,))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
