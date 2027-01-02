# Owner(s): ["module: dynamo"]
import operator

import torch
import torch._dynamo.testing
from torch._dynamo import polyfills, trace_rules
from torch._dynamo.backends.debugging import invoke_subgraph_inner_compiler
from torch._dynamo.trace_rules import is_callable_allowed
from torch.testing._internal.common_utils import HardwareClassification
from torch.testing._internal.dynamo_pytree_test_utils import PytreeRegisteringTestCase


def my_custom_function(x):
    return x + 1


class AllowInGraphTests(PytreeRegisteringTestCase):
    hw_classification = HardwareClassification.GENERIC

    def _override_trace_rule(self, fn, *, disallow=False):
        fn_id = id(fn)
        registries = (
            trace_rules._allowed_callable_ids,
            trace_rules._disallowed_callable_ids,
            trace_rules._nonstrict_trace_callable_ids,
        )
        prior_state = tuple(fn_id in registry for registry in registries)

        def restore():
            for registry, was_present in zip(registries, prior_state):
                registry.remove(fn_id)
                if was_present:
                    registry.add(fn_id)
            torch._dynamo.reset()

        self.addCleanup(restore)
        torch.compiler.allow_in_graph(fn)
        if disallow:
            torch._dynamo.disallow_in_graph(fn)
        torch._dynamo.reset()

    def test_disallow_in_graph(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(a):
            x = torch.add(a, 1)
            x = torch.add(x, 1)
            x = torch.sub(x, 1)
            x = torch.add(x, 1)
            x = torch.add(x, 1)
            return x

        torch._dynamo.disallow_in_graph(torch.sub)
        fn(torch.randn(10))
        torch._dynamo.allow_in_graph(torch.sub)

        # check for graph break on sub
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 4)

    def test_invoke_subgraph_wrapper_is_allow_in_graph(self):
        # `invoke_subgraph_inner_compiler` returns a boxed wrapper that, when
        # called, invokes an inner closure decorated with `@disable` and
        # `@torch._dynamo.allow_in_graph`. The id of that inner closure must
        # be in the allow_in_graph registry — otherwise dynamo's
        # `lookup_callable` will fall through to the disable check and graph
        # break, defeating the point of `allow_in_graph`.
        def f(x):
            return x + 1

        gm = torch.fx.symbolic_trace(f)
        boxed = invoke_subgraph_inner_compiler(gm, [torch.randn(4)])

        # The boxed wrapper closes over `invoke_subgraph_wrapper_unboxed`.
        self.assertEqual(
            boxed.__code__.co_freevars, ("invoke_subgraph_wrapper_unboxed",)
        )
        unboxed = boxed.__closure__[0].cell_contents

        self.assertTrue(is_callable_allowed(unboxed))

    def test_allow_in_graph(self):
        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(a):
            x = torch.add(a, 1)
            x = torch.add(x, 1)
            x = my_custom_function(x)
            x = torch.add(x, 1)
            x = torch.add(x, 1)
            return x

        torch._dynamo.allow_in_graph(my_custom_function)
        fn(torch.randn(10))
        torch._dynamo.disallow_in_graph(my_custom_function)

        # check for no graph break
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 5)

    def test_internal_comparisons_ignore_allow_in_graph(self):
        class SortKey:
            def __init__(self, value):
                self.value = value

            def __lt__(self, other):
                return self.value % 3 < other.value % 3

        def fn(x, y, z):
            values = [3, 4, 5]
            values.sort(key=SortKey)
            return max([x, y, z], key=lambda t: t.ndim).sum() + values[0]

        self._override_trace_rule(operator.lt)
        x, y, z = torch.randn(2), torch.randn(2, 2), torch.randn(2, 2, 2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x, y, z), fn(x, y, z))

    def test_internal_pytree_helper_ignores_allow_in_graph(self):
        from torch.utils import _pytree

        def fn(x):
            return x + (1 if _pytree.tree_is_leaf(x) else 2)

        self._override_trace_rule(_pytree._get_node_type)
        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    @torch._dynamo.config.patch(specialize_int=False, assume_static_by_default=False)
    def test_computed_lazy_operator_ignores_disallow_in_graph(self):
        def fn(x, a, b):
            return x * (a + b)

        self._override_trace_rule(operator.add, disallow=True)
        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x, 2, 3), fn(x, 2, 3))

    def test_internal_iterator_helper_ignores_allow_in_graph(self):
        class Sequence:
            def __init__(self, values):
                self.values = values

            def __len__(self):
                return len(self.values)

            def __getitem__(self, index):
                return self.values[index]

        def fn(x):
            return x + sum(reversed(Sequence([1, 2, 3])))

        self._override_trace_rule(polyfills.builtins.reversed_sequence_iterator)
        x = torch.ones(2)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    @torch._dynamo.config.patch(nested_graph_breaks=True)
    def test_context_wrapper_ignores_allow_in_graph(self):
        def target(y):
            return y.sin()

        def fn(x):
            return torch.no_grad()(target)(x)

        self._override_trace_rule(polyfills._fn_with_ctx)
        x = torch.randn(3)
        opt_fn = torch.compile(fn, backend="eager", fullgraph=True)
        self.assertEqual(opt_fn(x), fn(x))

    def test_allow_in_graph_no_id_reuse(self):
        cnts = torch._dynamo.testing.CompileCounter()

        def do_allow_in_graph(x):
            return x + 1

        torch._dynamo.allow_in_graph(do_allow_in_graph)
        del do_allow_in_graph

        # `id(dont_allow_in_graph)` would likely match `id(do_allow_in_graph)`
        # We want to make sure Dynamo always trace through
        # `dont_allow_in_graph`, by checking for the explicit graph break.
        def dont_allow_in_graph(x):
            torch._dynamo.graph_break()
            return x + 1

        @torch.compile(backend=cnts)
        def fn(a):
            x = torch.add(a, 1)
            x = torch.add(x, 1)
            x = dont_allow_in_graph(x)
            x = torch.add(x, 1)
            x = torch.add(x, 1)
            return x

        fn(torch.randn(10))

        # Check for graph break
        self.assertEqual(cnts.frame_count, 2)

    def test_incorrect_usage_disallow_in_graph(self):
        with self.assertRaisesRegex(RuntimeError, "disallow_in_graph is expected"):

            @torch._dynamo.disallow_in_graph
            def fn1(x):
                return x.cos()

    def test_allow_in_graph_inside_compile_gives_clear_error(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/178511
        # Calling allow_in_graph inside a compiled region is not supported.
        # Verify the error message guides users to annotate before compilation.
        def forward(x):
            wrapped_fn = torch.compiler.allow_in_graph(my_custom_function)
            return wrapped_fn(x)

        compiled = torch.compile(forward, fullgraph=True)  # noqa: UNSPECIFIED_BACKEND
        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "allow_in_graph",
        ):
            compiled(torch.randn(4))


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
