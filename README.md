# Caltech-CNS187-WM

Final project for Caltech's CNS/Bi/Ph/CS/NB 187: Neural Computation taught by Ueli Rutishauser and Markus Meister, Spring 2026

## Overall instructions

Choose one project from the prompts in this document. Do the research and prepare a maximal 10-slide presentation on the results. Submit this slide deck via Canvas by the deadline listed below. Also, create a Github repository with your code and other materials by which someone can reproduce your results. Publish the repo and add a link to the first slide. 

During the oral exam, you will give a max 10-minute presentation of this work, followed by 15 min of Q&A with the TAs and instructors. Expect to

## Deadlines

Deadlines  May 20, 11:59 PM: An interim report on your progress. In one page tell us which project you chose and how far you have come by now. Submit via Canvas. June 2, 11:59 PM: Slide deck for your oral exam presentation, including Github repo.


## My prompt: Topic 3: Models of working memory

Implement the feedforward network and the recurrent network (line attractor) in Goldman 2009. A useful citation for the recurrent network can be found here: Seung et al. 2000 (use the reduced model / mean-firing-rate version in Section 3&4). 

1. Replicate the results in Fig. 1 B-E and Fig. 7 of Goldman 2009. 
2. Do at least two of your own “experiments” – e.g. try different functions of inputs, tweak the  parameters, perform lesions, add additional layers or structures to compare the advantages and disadvantages of the two models. Some prompts here:  
    a. What if a random unit in the two models is lesioned? How would that affect the  output? 
   
   b. In Fig. 1 B, the input is a step function of time constant tau. What if the input is a  fluctuating current? What if the input is an ipsp?
   
   c. What if each layer of the feedforward network has more than one neuron  (all-to-all-connected but still feedforward)? What if you have multiple autapse neurons in a layer?
3. Evaluate the memory capacity, time constant of the output, and/or use other metrics of your  choice from the literature. Some prompts here:  
    a. The “magic number” for human working memory is seven, plus or minus two (Miller  1956). How could your two network models hold such information? (Here you could define your 7 pieces as 7 bits of information, 7 decimal numbers (which would be 23.25 bits), 7 English words, etc. Notice that the information increases and the prompt becomes more challenging for you. How many neurons would you need for each of the models to output the information in persistent activity for 10 seconds?
    
4. Discuss how you can make improvements and overcome their limitations respectively, with  biologically plausible mechanisms.


## AI Usage

In this project, I sought to not only learn about feedforward networks, line attractors, and memory but also how to most effectively use coding agents to maximize my productivity and learning. Therefore, I heavily relied on Claude Code for coding, and I used Claude and Gemini to help me brainstorm and revise my ideas and prepare for my final presentation. Overall, my AI usage deepened my understanding of the material in ways that could not have been possible (given my limited time to work on this project) without it. 