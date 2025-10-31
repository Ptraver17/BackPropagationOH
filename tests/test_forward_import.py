def test_imports():
    import src.nn.network as net
    import src.nn.layers as layers
    assert hasattr(net, 'NeuralNetwork')
    assert hasattr(layers, 'DenseLayer')