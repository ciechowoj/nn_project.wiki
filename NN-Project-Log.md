## Hello world!
#### 21 Jan 2016

Forked starter code from the nn homepage. Made it run on GPU.

## Some tidy-out.
#### 22 Jan 2016

Rewritten the code the way it is easier to tinker with now.

## Tinkering with maxout layers
#### 23 Jan 2016

Implemented a linear maxout layer. The best result so far 27.89%. Not good.

## More processing power.
#### 24 Jan 2016

So far I've been trying to run the training on my notebook GeForce 740M card. The speed wasn't very bad. It was taking about 2 minutes per epoch. So, not very good too. I've expected great boost when I run it on lab's computers (GTX 780, by the way, where is that GTX 980 advertised in lab guide? Because I cannot spot it. Gas someone stolen it?). It took me a while to setup my computations there, but after a few hours of tinkering (and cursing - having no access to apt-get sucks), I had my training running there and... I was disappointed. It doesn't run so much better at all. 2.5 faster? c'mon. 

Current test error rate is 25.58%. This one comes from the slightly enlarged starter code network. When it stuck at 26%, I lowered the learning rate and momentum a bit by hand, and it helped to reach the next 1 %. Maybe I should change the learning rate scheduling in some way?

And I did more experiments with maxout layers, but I still don't know how to train them. So, far I've just tried to replace the affine and rectifier layers with the maxout but 40% is the best I can do.