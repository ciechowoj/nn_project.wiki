## Overfitting.
#### 29 Jan 2016

I'm training following network:

	nn = compose(
		conv2D(3, 64, 5), 
		relu(), 
		max_pool_2d(2),
		conv2D(64, 128, 5), 
		relu(), 
		max_pool_2d(2),
		flatten(),
		xaffine(3200, 625),
		relu(),
		xaffine(625, 10),
		relu(),
		softmax()
		)

And the results of training are:

	|----------------------|-------------------|-------------------|--------------------|--------------------|
	|     epoch//batch     | validation error  | avg. train error  |   avg. train nll   |  avg. train loss   |
	|----------------------|-------------------|-------------------|--------------------|--------------------|
	|    1 / 3 / 1600      |             50.40 |             62.56 |            1.78533 |            7.10849 |
	|----------------------|-------------------|-------------------|--------------------|--------------------|
	|    2 / 5 / 3200      |             43.31 |             44.01 |            1.24278 |            6.14392 |
	|----------------------|-------------------|-------------------|--------------------|--------------------|
	.                      .                   .                   .                    .                    .
	|----------------------|-------------------|-------------------|--------------------|--------------------|
	|   19 / 35 / 30400    |             27.57 |              2.27 |           0.108749 |            1.53602 |
	|----------------------|-------------------|-------------------|--------------------|--------------------|
	.                      .                   .                   .                    .                    .
	|----------------------|-------------------|-------------------|--------------------|--------------------|
	|   36 / 55 / 57600    |             29.00 |              0.64 |          0.0603659 |           0.623329 |
	|----------------------|-------------------|-------------------|--------------------|--------------------|
	|   37 / 55 / 59200    |             29.25 |              0.76 |           0.062785 |           0.604012 |
	|----------------------|-------------------|-------------------|--------------------|--------------------|
	|   38 / 55 / 60800    |             26.88 |              0.91 |           0.067559 |           0.589266 |
	|----------------------|-------------------|-------------------|--------------------|--------------------|

The network is clearly overfitting. I'll try to generate some more data and retrain the network again.

## More processing power.
#### 24 Jan 2016

So far I've been trying to run the training on my notebook GeForce 740M card. The speed wasn't very bad. It was taking about 2 minutes per epoch. So, not very good too. I've expected great boost when I run it on lab's computers (GTX 780, by the way, where is that GTX 980 advertised in lab guide? Because I cannot spot it. Gas someone stolen it?). It took me a while to setup my computations there, but after a few hours of tinkering (and cursing - having no access to apt-get sucks), I had my training running there and... I was disappointed. It doesn't run so much better at all. 2.5 faster? c'mon. 

Current test error rate is 25.58%. This one comes from the slightly enlarged starter code network. When it stuck at 26%, I lowered the learning rate and momentum a bit by hand, and it helped to reach the next 1 %. Maybe I should change the learning rate scheduling in some way?

And I did more experiments with maxout layers, but I still don't know how to train them. So, far I've just tried to replace the affine and rectifier layers with the maxout but 40% is the best I can do.

## Tinkering with maxout layers
#### 23 Jan 2016

Implemented a linear maxout layer. The best result so far 27.89%. Not good.

## Some tidy-out.
#### 22 Jan 2016

Rewritten the code the way it is easier to tinker with now.

## Hello world!
#### 21 Jan 2016

Forked starter code from the nn homepage. Made it run on GPU.
