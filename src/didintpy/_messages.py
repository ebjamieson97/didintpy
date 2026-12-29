###########################################################################################
# _messages.py: the package's error and warning classes, and helpers for the wording      #
# of messages                                                                             #
###########################################################################################

import os
import sys
import warnings


class DiDIntError(ValueError):
    """An argument or the data cannot be used. A subclass of `ValueError`."""


class DiDIntWarning(UserWarning):
    """The category of every warning that the package gives. A subclass of `UserWarning`."""


_PACKAGE_FOLDER = os.path.dirname(os.path.abspath(__file__))


def warn(message):

    # Give a DiDIntWarning that points to the line of the user's code that called the package
    frame, level = sys._getframe(1), 2
    while frame.f_back is not None and os.path.dirname(os.path.abspath(frame.f_code.co_filename)) == _PACKAGE_FOLDER:
        frame, level = frame.f_back, level + 1
    warnings.warn(message, DiDIntWarning, stacklevel=level)


def join(items, separator=", "):

    # The items as strings, separated by commas
    return separator.join(str(item) for item in items)


def quoted_list(items):

    # The items as a list in double quotes, for example ["hom", "time"]
    return "[" + ", ".join(f'"{item}"' for item in items) + "]"
