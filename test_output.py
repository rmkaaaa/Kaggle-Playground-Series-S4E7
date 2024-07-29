import unittest
import pandas as pd
from check_output import validate

class Checks(unittest.TestCase):
    def test_schema_and_values(self):
        s = pd.DataFrame([[1, 0.25], [2, 0.25]],columns=['id', 'Response'])
        validate(s,s)
        for bad in (s.iloc[::-1],s.iloc[:1],s.assign(id=1),s.drop(columns='id'),
                    s.assign(Response=1.2),s.assign(Response=float('nan'))):
            with self.assertRaises(ValueError):
                validate(bad,s)
