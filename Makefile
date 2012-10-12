all: doc

doc: doxygen/html/index.html

doxygen/html/index.html: $(shell find shortrange-md -name '*.[ch]*') $(shell find cuda_helper -name '*.[ch]*')
	doxygen Doxyfile

.PHONY: all doc
