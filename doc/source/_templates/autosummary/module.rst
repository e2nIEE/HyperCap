{{ name | escape | underline }}

.. currentmodule:: {{ fullname }}

.. automodule:: {{ fullname }}

{% if modules %}
.. rubric:: Submodules

.. autosummary::
   :nosignatures:
   :toctree:
   :recursive:
{% for item in modules %}
   ~{{ item | replace(fullname ~ '.', '') }}
{%- endfor %}
{% endif %}

{% if functions %}
.. rubric:: Module functions

.. autosummary::
   :nosignatures:
   :toctree:
{% for item in functions %}
   ~{{ item | replace(fullname ~ '.', '') }}
{%- endfor %}
{% endif %}

{% if classes %}
.. rubric:: Classes

.. autosummary::
   :nosignatures:
   :toctree:
{% for item in classes %}
   ~{{ item | replace(fullname ~ '.', '') }}
{%- endfor %}
{% endif %}