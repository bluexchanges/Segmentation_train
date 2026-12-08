import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
import torch
import expanded_data as data
from expanded_train import evaluate_native
torch.set_num_threads(1)


class NativeGeometryTests(unittest.TestCase):
    def test_batch_padding_preserves_pixels_and_void(self):
        items=[dict(image=torch.full((3,h,w),float(i+1)),
                    target=torch.full((h,w),i+1,dtype=torch.long),image_id=str(i))
               for i,(h,w) in enumerate([(11,17),(32,33)])]
        batch=data.collate_native(items)
        self.assertEqual(tuple(batch["images"].shape),(2,3,32,64))
        self.assertEqual(batch["sizes"],[(11,17),(32,33)])
        self.assertTrue(torch.equal(batch["images"][0,:,:11,:17],items[0]["image"]))
        self.assertTrue(torch.all(batch["images"][0,:,11:,:]==0))
        self.assertTrue(torch.all(batch["targets"][0,11:,:]==255))
        self.assertEqual(int((batch["targets"]!=255).sum()),11*17+32*33)

    def test_evaluation_crops_padding_instead_of_resizing(self):
        target=(torch.arange(17*23)%7).reshape(17,23)
        batch=data.collate_native([dict(image=torch.zeros(3,17,23),target=target,image_id="x")])
        logits=torch.full((1,7,32,32),-20.0)
        logits[:,6,:,:]=20.0
        for y in range(17):
            for x in range(23):
                logits[0,:,y,x]=-20.0
                logits[0,target[y,x],y,x]=20.0
        class Fixed(torch.nn.Module):
            def forward(self,images):
                return logits
        result=evaluate_native(Fixed(),[batch])
        self.assertTrue(result["valid"])
        self.assertEqual(result["valid_pixels"],17*23)
        self.assertEqual(result["miou"],1.0)
        self.assertLess(result["loss"],1e-5)

    def test_batching_is_complete_and_reproducible(self):
        ids=[f"image_{i}" for i in range(700)]
        rows=[dict(image_id=i,width=500 if n%2 else 250,height=375 if n%2 else 500)
              for n,i in enumerate(ids)]
        a=data.native_batches(ids,rows,training=True,seed=42,epoch=3)
        b=data.native_batches(ids,rows,training=True,seed=42,epoch=3)
        self.assertEqual(a,b)
        self.assertEqual(len(a),88)
        self.assertEqual(len(a[-1]),4)
        flattened=sum(a,[])
        self.assertEqual(len(flattened),700)
        self.assertEqual(set(flattened),set(range(700)))
        self.assertTrue(all(1<=len(batch)<=8 for batch in a))
        self.assertNotEqual(a,data.native_batches(ids,rows,training=True,seed=42,epoch=4))

    def test_dataset_retains_native_dimensions_and_void(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"JPEGImages").mkdir()
            (root/"SegmentationClass").mkdir()
            Image.new("RGB",(59,37),(0,0,0)).save(root/"JPEGImages/a.jpg")
            mask=np.zeros((37,59),dtype=np.uint8)
            mask[:,10:20]=5
            mask[0,0]=255
            Image.fromarray(mask).save(root/"SegmentationClass/a.png")
            with patch.object(data,"VOC",root):
                sample=data.NativeDataset(["a"])[0]
                self.assertEqual(tuple(sample["image"].shape),(3,37,59))
                self.assertEqual(tuple(sample["target"].shape),(37,59))
                self.assertEqual(sample["target"][0,0].item(),255)
                self.assertTrue(torch.all(sample["target"][:,10:20]==1))
                first=data.NativeDataset(["a"],training=True,seed=42,epoch=2)[0]
                torch.rand(100)
                second=data.NativeDataset(["a"],training=True,seed=42,epoch=2)[0]
                self.assertTrue(torch.equal(first["target"],second["target"]))
                self.assertEqual(tuple(first["image"].shape),(3,37,59))


if __name__=="__main__":
    unittest.main()
