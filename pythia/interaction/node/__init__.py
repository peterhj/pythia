"""The node server: this node's root contexts, as web pages, read-only, but for what the
glui view keeps.

``python3 -m pythia.interaction.node`` serves the root contexts that the
node's registry lists (``pythia/interaction/registry.py``),
``~/.pythia/interaction/`` by default, wherever their saves are, at
``http://127.0.0.1:8765/TOKEN/``, in glui's widgets (``view.py``), whose
settings it keeps across its runs, in ``~/.pythia/node/`` unless ``--store``
says otherwise (``store.py``), with a dot before each context that says what
it's doing, by the lock that a CLI holds on its save (``activity.py``); and,
at ``/TOKEN/legacy/``, the contexts, each one's turns, each turn's items, and
each item whole, as plain pages without script (``pages.py``). With ``--stdio``, it
answers on its standard streams instead, for a node server elsewhere that
reaches this node by ssh (``stdio.py``); and, for each remote node that its
settings, ``~/.pythia/node.ini``, name, with its ssh details (``config.py``),
or that ``--remote HOST`` names, it shows the pages of its root contexts too,
at ``/TOKEN/n/HOST/``, as such a node server there answers them
(``remote.py``). ``python3 -m pythia.interaction.node.gateway.acme`` gets the node gateway's
certificate, which its settings' ``[gateway]`` and ``[acme]`` say, from an ACME CA
such as Let's Encrypt, by DNS-01 challenges written through Cloudflare's DNS
API (``gateway/acme/``). It began as wui, a server for a directory of saves, and it
uses only the standard library.
"""
