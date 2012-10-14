all: doc

doc: doxygen/html/index.html

doxygen/html/index.html: Doxyfile $(shell find shortrange-md -name '*.[ch]*') $(shell find cuda_helper -name '*.[ch]*')
	doxygen $<

clean:
	rm -r doxygen

.PHONY: all doc clean
