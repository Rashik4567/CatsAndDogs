#!/usr/bin/env python3

import numpy as np
import cv2
import glob
import math


class NeuralNetwork:
    def __init__(self):
        # Layers
        self.layer1 = np.zeros((500, 1))
        self.layer2 = np.zeros((100, 1))
        self.layer3 = np.zeros((50, 1))
        self.layer4 = np.zeros((10, 1))
        self.answerLayer = np.zeros((2, 1))

        # Weights
        self.weightLayer1 = np.random.randint(-1, 1, (500, 4096))
        self.weightLayer2 = np.random.randint(-1, 1, (100, 500))
        self.weightLayer3 = np.random.randint(-1, 1, (50, 100))
        self.weightLayer4 = np.random.randint(-1, 1, (10, 50))
        self.answerLayerWeight = np.random.randint(-1, 1, (2, 10))

        # Biases
        self.biasLayer1 = np.random.randint(-1, 1, (500, 1))
        self.biasLayer2 = np.random.randint(-1, 1, (100, 1))
        self.biasLayer3 = np.random.randint(-1, 1, (50, 1))
        self.biasLayer4 = np.random.randint(-1, 1, (10, 1))
        self.answerBias = np.random.randint(-1, 1, (2, 1))

        self.vSigmoid = np.vectorize(self.sigmoid)
        self.vDerivedSigmoid = np.vectorize(self.derivedSigmoid)

    def sigmoid(self, value) -> float:
        value = np.int32(value)
        return 1 / (1 + (math.exp(-value * 0.1)))

    def derivedSigmoid(self, x):
        return (np.exp(-x * 0.1)) / (10 * ((1 + (np.exp(-x * 0.1))) ** 2))

    def forwardPass(self) -> np.ndarray:
        self.layer1 = self.vSigmoid(
            np.dot(self.weightLayer1, self.loadedData) + self.biasLayer1
        )
        self.layer2 = self.vSigmoid(
            np.dot(self.weightLayer2, self.layer1) + self.biasLayer2
        )
        self.layer3 = self.vSigmoid(
            np.dot(self.weightLayer3, self.layer2) + self.biasLayer3
        )
        self.layer4 = self.vSigmoid(
            np.dot(self.weightLayer4, self.layer3) + self.biasLayer4
        )
        self.answerLayer = self.vSigmoid(
            np.dot(self.answerLayerWeight, self.layer4) + self.answerBias
        )
        return self.answerLayer

    def cost(self, targetAnswer: int) -> float:
        """calculate cost for current weights and biases. targetAnswer: 1 means cat, 0 means dog."""
        if targetAnswer == 1:
            return math.pow((1 - self.answerLayer[0][0]), 2) + math.pow(
                self.answerLayer[1][0], 2
            )
        return math.pow((self.answerLayer[0][0]), 2) + math.pow(
            1 - self.answerLayer[1][0], 2
        )

    def gradientDecend(
        self, currentLayer, previousLayer, targetLayer, weighets, biases
    ):
        """Gradient decend for the current layer"""
        error = currentLayer - targetLayer
        gradient = error * self.vDerivedSigmoid(currentLayer)
        weight_update = np.dot(gradient, previousLayer.T)
        weighets -= 0.01 * weight_update
        biases -= 0.01 * gradient

        pass

    def backPropagation(self, dataGlob):
        for i, file in enumerate(dataGlob):
            if i == 99:
                break

    def loadData(self, dataPath) -> None:
        """Load an image to either train or test the network"""

        self.dataPath = dataPath
        try:
            self.image = cv2.resize(
                cv2.imread(self.dataPath, cv2.IMREAD_GRAYSCALE), (64, 64)
            )
            # self.image = cv2.imread(self.dataPath, cv2.IMREAD_GRAYSCALE)

            if self.image is None:
                raise FileNotFoundError
        except FileNotFoundError:
            print("Invalid data path: Path does not exist or not an image.")

        self.loadedData = self.vSigmoid(np.reshape(self.image, (4096, 1)))

    def train(self, dir: str, answer: int, format="png"):
        """Train with known images with the file format
        from the directory provided and try to match the answer.
        answer: 1 means cat, 0 means dog"""

        if answer not in [1, 0]:
            raise ValueError("Answer must be either 1 or 0")
        dir.rstrip("/\\")
        files = glob.glob(f"{dir}/*.{format}")
        costs = []

        for i, file in enumerate(files):
            if i == 99:
                break
            self.loadData(file)
            self.forwardPass()
            costs.append(self.cost(answer))

        self.backPropagation(files)
        return costs

    def test(self, testData: list) -> float:
        correct = 0
        for data in testData:
            self.loadData(data[0])
        return correct / len(testData)

    def showLoadedImage(self) -> None:
        """Show the currently loaded image"""
        if self.image is None:
            print("No valid image is loaded.")
            return
        cv2.imshow("Image", self.image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


testNetwork = NeuralNetwork()

testNetwork.loadData("./data/cat/0.png")
print(testNetwork.train("./data/cat", 1))
 