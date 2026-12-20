from pyquivalent import infer


def test_inference_r():
    assert infer.r_packages("library(fixest)\nbroom::tidy(x)\nstats::lm") == ["fixest", "broom"]


def test_r_forms_and_dedup():
    code = 'library("a")\nrequire(b)\nrequireNamespace("c")\nd:::f(1)\nlibrary(a)\nutils::head'
    assert infer.r_packages(code) == ["a", "b", "c", "d"]


def test_inference_python():
    code = "import pyfixest as pf\nfrom sklearn.linear_model import X\nimport os"
    assert infer.python_packages(code) == ["pyfixest", "scikit-learn"]


def test_python_dotted_and_relative():
    code = "import numpy.linalg\nfrom . import x\nimport PIL.Image\nimport yaml, json"
    assert infer.python_packages(code) == ["numpy", "pillow", "pyyaml"]


def test_python_syntax_error_gives_empty():
    assert infer.python_packages("def (") == []
