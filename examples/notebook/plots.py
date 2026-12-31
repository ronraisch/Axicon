def preview(image, mask):
    from matplotlib import pyplot as plt

    plt.imshow(image)
    plt.imshow(mask, alpha=0.35)
    plt.show()
