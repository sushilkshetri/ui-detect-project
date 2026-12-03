"""
Build the crawl list.

The pilot showed homepages give plenty of links and buttons but almost no
inputs, checkboxes or dropdowns. So the list mixes two sources:

  - general sites, for links, buttons and images
  - form-heavy pages, for inputs, checkboxes and dropdowns

If you download the Tranco list to tranco.csv it will be used for the general
sites. Otherwise a built-in list is used.
"""

import csv
from pathlib import Path

# Pages that are mostly forms. Documentation, component libraries and
# automation practice sites: real HTML, no bot blocking.
FORM_PAGES = [
       "https://react-bootstrap.netlify.app/docs/forms/checks-radios/",
    "https://react-bootstrap.netlify.app/docs/forms/select/",
    "https://chakra-ui.com/docs/components/checkbox",
    "https://chakra-ui.com/docs/components/select",
    "https://chakra-ui.com/docs/components/radio",
    "https://semantic-ui.com/collections/form.html",
    "https://semantic-ui.com/modules/checkbox.html",
    "https://semantic-ui.com/modules/dropdown.html",
    "https://www.primefaces.org/primeng/checkbox",
    "https://primevue.org/checkbox/",
    "https://primevue.org/select/",
    "https://vuetifyjs.com/en/components/checkboxes/",
    "https://vuetifyjs.com/en/components/selects/",
    "https://element-plus.org/en-US/component/checkbox.html",
    "https://element-plus.org/en-US/component/select.html",
    "https://tailwindui.com/components/application-ui/forms/checkboxes",
    "https://www.radix-ui.com/primitives/docs/components/checkbox",
    "https://www.radix-ui.com/primitives/docs/components/select",
    "https://ui.shadcn.com/docs/components/checkbox",
    "https://ui.shadcn.com/docs/components/select",
    "https://www.lambdatest.com/selenium-playground/checkbox-demo",
    "https://www.lambdatest.com/selenium-playground/select-dropdown-demo",
    "https://www.lambdatest.com/selenium-playground/input-form-demo",
    "https://testpages.eviltester.com/styled/basic-html-form-test.html",
    "https://testpages.herokuapp.com/styled/basic-html-form-test.html",
    "https://formy-project.herokuapp.com/form",
    "https://practice.expandtesting.com/inputs",
    "https://practice.expandtesting.com/checkboxes",
    "https://practice.expandtesting.com/dropdown",
    "https://react-bootstrap.netlify.app/docs/forms/checks-radios/",
    "https://react-bootstrap.netlify.app/docs/forms/select/",
    "https://chakra-ui.com/docs/components/checkbox",
    "https://chakra-ui.com/docs/components/select",
    "https://chakra-ui.com/docs/components/radio",
    "https://semantic-ui.com/collections/form.html",
    "https://semantic-ui.com/modules/checkbox.html",
    "https://semantic-ui.com/modules/dropdown.html",
    "https://www.primefaces.org/primeng/checkbox",
    "https://primevue.org/checkbox/",
    "https://primevue.org/select/",
    "https://vuetifyjs.com/en/components/checkboxes/",
    "https://vuetifyjs.com/en/components/selects/",
    "https://element-plus.org/en-US/component/checkbox.html",
    "https://element-plus.org/en-US/component/select.html",
    "https://tailwindui.com/components/application-ui/forms/checkboxes",
    "https://www.radix-ui.com/primitives/docs/components/checkbox",
    "https://www.radix-ui.com/primitives/docs/components/select",
    "https://ui.shadcn.com/docs/components/checkbox",
    "https://ui.shadcn.com/docs/components/select",
    "https://www.lambdatest.com/selenium-playground/checkbox-demo",
    "https://www.lambdatest.com/selenium-playground/select-dropdown-demo",
    "https://www.lambdatest.com/selenium-playground/input-form-demo",
    "https://testpages.eviltester.com/styled/basic-html-form-test.html",
    "https://testpages.herokuapp.com/styled/basic-html-form-test.html",
    "https://formy-project.herokuapp.com/form",
    "https://practice.expandtesting.com/inputs",
    "https://practice.expandtesting.com/checkboxes",
    "https://practice.expandtesting.com/dropdown",
]

# Used when tranco.csv is missing. Sites that render without JavaScript
# tricks and do not block headless browsers.
FALLBACK_SITES = [
    "https://en.wikipedia.org", "https://www.bbc.com", "https://arxiv.org",
    "https://news.ycombinator.com", "https://www.nasa.gov", "https://pypi.org",
    "https://www.gov.uk", "https://developer.mozilla.org", "https://openlibrary.org",
    "https://www.python.org", "https://www.mozilla.org", "https://www.ted.com",
    "https://www.kaggle.com", "https://www.coursera.org", "https://www.imdb.com",
    "https://www.cbc.ca", "https://www.theguardian.com", "https://www.npr.org",
    "https://www.reuters.com", "https://apnews.com", "https://www.sciencedaily.com",
    "https://www.nature.com", "https://www.ieee.org", "https://www.acm.org",
    "https://stackoverflow.com", "https://github.com", "https://gitlab.com",
    "https://www.docker.com", "https://kubernetes.io", "https://nodejs.org",
    "https://reactjs.org", "https://vuejs.org", "https://angular.io",
    "https://djangoproject.com", "https://flask.palletsprojects.com",
    "https://pytorch.org", "https://www.tensorflow.org", "https://scikit-learn.org",
    "https://numpy.org", "https://pandas.pydata.org", "https://matplotlib.org",
    "https://jupyter.org", "https://www.anaconda.com", "https://code.visualstudio.com",
    "https://www.jetbrains.com", "https://www.postgresql.org", "https://www.mysql.com",
    "https://redis.io", "https://www.mongodb.com", "https://www.sqlite.org",
]

# Common second pages worth trying on a general site. Many will 404, and the
# collector simply records those as failures.
SECOND_PATHS = ["/about", "/search", "/contact", "/help", "/login", "/docs"]


def load_tranco(path="tranco.csv", limit=300):
    """Read a Tranco CSV if present. Format is rank,domain with no header."""
    p = Path(path)
    if not p.exists():
        return None
    sites = []
    with p.open() as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                sites.append(f"https://{row[1]}")
            if len(sites) >= limit:
                break
    return sites


def build(n_general=2000, second_page=True, tranco_path="tranco.csv"):
    """Return the full list of URLs to crawl."""
    general = load_tranco(tranco_path, n_general)
    if general is None:
        print(f"{tranco_path} not found, using the built-in site list")
        general = FALLBACK_SITES
    else:
        print(f"loaded {len(general)} sites from {tranco_path}")

    urls = list(general)

    if second_page:
        # One extra page per site, cycling through the common paths so the
        # list is varied rather than 300 copies of /about.
        for i, site in enumerate(general):
            urls.append(site.rstrip("/") + SECOND_PATHS[i % len(SECOND_PATHS)])

    urls += FORM_PAGES

    # Drop duplicates, keep order.
    seen, out = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)

    print(f"{len(out)} URLs total "
          f"({len(general)} sites, "
          f"{len(out) - len(general) - len(FORM_PAGES)} second pages, "
          f"{len(FORM_PAGES)} form pages)")
    return out


if __name__ == "__main__":
    for u in build()[:20]:
        print(u)
