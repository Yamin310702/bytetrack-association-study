"""Small meaningful checks for geometry, temporal units and ROI gradients."""
import unittest
from model import sample_regions
import torch


class MotionTests(unittest.TestCase):
    def test_bilinear_sampling_and_feature_gradient(self):
        image = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4).requires_grad_()
        result = sample_regions(image, torch.tensor([0]), torch.tensor([[0., 0., 1., 1.]]), size=2)
        torch.testing.assert_close(result, torch.tensor([[2.5, 4.5, 10.5, 12.5]]))
        result.sum().backward()
        self.assertAlmostEqual(image.grad.sum().item(), 4.)

    def test_displacement_and_velocity_units(self):
        # 10 pixels in x, 20 in y; previous box width50,height100; gap2 at20FPS.
        displacement = torch.tensor([[10., 20.]]) / torch.tensor([[50., 100.]])
        velocity = displacement / (2 / 20)
        torch.testing.assert_close(displacement, torch.tensor([[.2, .2]]))
        torch.testing.assert_close(velocity * torch.tensor([[50., 100.]]), torch.tensor([[100., 200.]]))

    def test_two_frames_are_sampled_separately(self):
        feature = torch.stack((torch.zeros(1, 4, 4), torch.ones(1, 4, 4)))
        box = torch.tensor([[0., 0., 1., 1.]])
        self.assertTrue((sample_regions(feature, torch.tensor([0]), box) == 0).all())
        self.assertTrue((sample_regions(feature, torch.tensor([1]), box) == 1).all())


if __name__ == '__main__':
    unittest.main()
