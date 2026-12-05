"""Display inline SVG figures with ASCII-compatible notebook output."""

from IPython.display import SVG


class NotebookSVG(SVG):
    """Keep non-ASCII labels as numeric XML references in saved notebook output."""

    def _repr_svg_(self):
        """Encode labels after IPython has parsed and reserialized the SVG."""
        return self.data.encode('ascii', 'xmlcharrefreplace').decode('ascii'), self.metadata
