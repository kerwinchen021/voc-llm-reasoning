import unittest
import numpy as np
from scripts.extract_trajectory_signal import summarize


class TrajectorySignalTest(unittest.TestCase):
    def test_prompt_positions_excluded(self):
        x=np.array([[999.,999.],[1.,2.],[3.,4.],[5.,6.],[7.,8.]])
        z=summarize(x,x/2,1)
        np.testing.assert_array_equal(z[0],[7,8])
        np.testing.assert_array_equal(z[1],[4,5])
        np.testing.assert_array_equal(z[2],[4,4])
        np.testing.assert_array_equal(z[3],[2,2.5])
        x[0]=-999
        np.testing.assert_array_equal(summarize(x,x/2,1),z)

    def test_single_prefix_token_has_zero_half_change(self):
        x=np.array([[100.,100.],[1.,2.]])
        np.testing.assert_array_equal(summarize(x,x,1)[2],[0,0])
        with self.assertRaises(Exception):summarize(x,x,2)


if __name__ == "__main__":unittest.main()
