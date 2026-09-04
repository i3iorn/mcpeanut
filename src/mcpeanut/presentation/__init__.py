from mcpeanut.presentation.layout import Box
from mcpeanut.presentation.output import Output
from mcpeanut.presentation.style import ROUNDED
from mcpeanut.presentation.terminal import Terminal
from mcpeanut.presentation.text import TerminalText
from mcpeanut.presentation.widgets import PeanutWidgets

text = TerminalText()

box = Box(
    text=text,
    style=ROUNDED,
)

widgets = PeanutWidgets(
    text=text,
    box=box,
)

terminal = Terminal()

output = Output(
    terminal=terminal,
    widgets=widgets,
)
