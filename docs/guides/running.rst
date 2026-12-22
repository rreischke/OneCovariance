Running the code
================

The code runs upon the use of a ``config.ini`` file which uses the ``config-parser`` module. 
When you have specified all the settings in the ini-file the code can be simply run by executing the
module ``covariance.py``

.. code-block:: bash

    python covariance.py my_config_file_name.ini

If no ini file is specified the code will search for the standard ``config.ini`` and run with it.

Several ini files can be given; later files override the keys they contain in the earlier ones. This makes it easy to vary a few
parameters of a fixed setup (e.g. for scale cuts or stability tests) without copying the full configuration. For example, with
``lmax300.ini`` containing only

.. code-block:: ini

    [covELLspace settings]
    ell_max_lensing = 300

    [output settings]
    output_suffix = lmax300

the command

.. code-block:: bash

    python covariance.py my_config_file_name.ini lmax300.ini

runs ``my_config_file_name.ini`` with ``ell_max_lensing = 300`` and appends ``_lmax300`` to all output files (so that runs do not
overwrite each other). A sweep over several values is then a simple loop in the shell.

We will specify a few example ini files in the