import unittest
import numpy as np
import dither_quantization as d


class DitherTests(unittest.TestCase):
    def test_real_metadata_roundtrip_reconstructs_without_source(self):
        x=np.array([0.,1e-3+2e-4j,-.5+.25j],np.complex64)
        q,h,info=d.encode_indices(x,2**-16,'guarded',(10,20))
        a=d.decode_indices(q,h);b=d.decode_indices(q.copy(),bytes(h))
        np.testing.assert_array_equal(a.view(np.uint32),b.view(np.uint32))
        self.assertEqual(len(h),40);self.assertGreater(info['guard'],0)
        self.assertLessEqual(np.max(abs((a.astype(complex)-x).view(float))),2**-16)

    def test_seed_and_stage_streams_are_distinct_and_reproducible(self):
        k=d.stage_key('x',.01,'guarded',1,2)
        np.testing.assert_array_equal(d.dither_values(100,.02,k),d.dither_values(100,.02,k))
        other=d.stage_key('x',.01,'guarded',1,3)
        self.assertNotEqual(k,other)
        self.assertFalse(np.array_equal(d.dither_values(100,.02,k),d.dither_values(100,.02,other)))

    def test_zero_indices_are_not_zero_decoded_amplitudes(self):
        x=np.zeros(16,np.complex64);q,h,_=d.encode_indices(x,2**-16,'naive',(1,2))
        self.assertTrue(np.all(q==0))
        self.assertTrue(np.all(d.decode_indices(q,h).view(np.float32)!=0))

    def test_guard_uses_possible_output_magnitude_even_for_zero_input(self):
        delta,g=d.delta_for(np.zeros(3),2**-16,'guarded')
        self.assertGreater(g,0);self.assertLess(delta,2**-15)

    def test_guard_covers_fp32_exponent_boundaries_and_sparse_state(self):
        for magnitude in [0., .5, 1., 2., np.nextafter(np.float32(1.),np.float32(0.))]:
            x=np.zeros(32,np.complex64);x[0]=magnitude
            for seed in range(4):
                q,h,_=d.encode_indices(x,2**-16,'guarded',(seed,7))
                y=d.decode_indices(q,h)
                self.assertLessEqual(np.max(abs((y.astype(complex)-x).view(float))),2**-16)

    def test_no_second_lossy_quantization_is_allowed(self):
        q=np.array([1+2j,0+0j],np.complex64);r=q.copy();r[0]+=1
        with self.assertRaises(AssertionError):d.require_exact_indices(q,r)
        d.require_exact_indices(q,q.copy())

    def test_nonfinite_overload_and_unrepresentable_bound_rejected(self):
        for x in [np.array([np.nan+0j],np.complex64),np.array([np.inf+0j],np.complex64)]:
            with self.assertRaises(ValueError):d.encode_indices(x,.01,'naive',(1,2))
        with self.assertRaises(ValueError):d.encode_indices(np.array([1+0j],np.complex64),2**-30,'naive',(1,2))
        with self.assertRaises(ValueError):d.encode_indices(np.array([1+0j],np.complex64),2**-30,'guarded',(1,2))

    def test_corrupt_header_and_noninteger_payload_rejected(self):
        q,h,_=d.encode_indices(np.array([.1+.2j],np.complex64),.01,'naive',(1,2))
        with self.assertRaises(ValueError):d.decode_indices(q,b'bad')
        with self.assertRaises(ValueError):d.decode_indices(q,h[:4]+b'\x02'+h[5:])
        with self.assertRaises(ValueError):d.decode_indices(np.array([.5+0j],np.complex64),h)

    def test_discrete_uniform_endpoints_are_strictly_inside_cell(self):
        values=d.dither_values(10000,.02,(8,9))
        self.assertTrue(np.all(values>-.01));self.assertTrue(np.all(values<.01))


if __name__=='__main__':unittest.main()
